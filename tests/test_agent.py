"""Harness tests.

The agent itself never uses canned answers. These tests replace the LLM with a scripted
stub purely to check the surrounding machinery: JSON parsing, the sandbox, the loop,
verification, context compaction and budgets.
"""

import json
import re

import pytest

from agent.core import Agent, parse_json_object
from agent.memory import Memory
from agent.tools import ToolBox


class FakeLLM:
    """Returns scripted replies per module, identified by the [module: x] tag."""

    def __init__(self, **queues):
        self.queues = {k: list(v) for k, v in queues.items()}
        self.calls = []

    def complete(self, system, messages):
        match = re.search(r"\[module: (\w+)\]", system)
        module = match.group(1) if match else "unknown"
        self.calls.append((module, [dict(m) for m in messages]))
        queue = self.queues.get(module)
        if not queue:
            raise AssertionError(f"unexpected call to module '{module}'")
        item = queue.pop(0)
        return item if isinstance(item, str) else json.dumps(item)

    def modules(self, name):
        return [c for c in self.calls if c[0] == name]


PLAN = {"objective": "test", "success_criteria": ["done"], "steps": ["do it"]}
PASS = {"verdict": "pass", "critique": ""}


def make_agent(tmp_path, llm, **kwargs):
    return Agent(
        llm,
        ToolBox(tmp_path),
        Memory(tmp_path / ".agent_memory.json"),
        verbose=False,
        **kwargs,
    )


# ------------------------------------------------------------------ parsing
def test_parse_json_variants():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('Sure!\n```json\n{"a": 2}\n```') == {"a": 2}
    assert parse_json_object('blah {"a": {"b": 3}} trailing') == {"a": {"b": 3}}
    assert parse_json_object("no json here") is None
    assert parse_json_object("") is None


# -------------------------------------------------------------------- tools
def test_file_tools_roundtrip_and_sandbox(tmp_path):
    tb = ToolBox(tmp_path)
    assert "Wrote" in tb.execute("write_file", {"path": "sub/a.txt", "content": "hello"})
    assert tb.execute("read_file", {"path": "sub/a.txt"}) == "hello"
    assert "sub/a.txt" in tb.execute("list_files", {})
    assert tb.execute("read_file", {"path": "../../etc/passwd"}).startswith("ERROR")
    assert tb.execute("write_file", {"path": "/tmp/evil.txt", "content": "x"}).startswith("ERROR")


def test_unknown_tool_and_bad_args(tmp_path):
    tb = ToolBox(tmp_path)
    assert tb.execute("nope", {}).startswith("ERROR: unknown tool")
    assert tb.execute("read_file", {"wrong": 1}).startswith("ERROR: bad arguments")


def test_run_python_output_and_timeout(tmp_path):
    tb = ToolBox(tmp_path, python_timeout=1)
    assert "4" in tb.execute("run_python", {"code": "print(2 + 2)"})
    assert "timed out" in tb.execute("run_python", {"code": "import time; time.sleep(5)"})


def test_run_python_hides_api_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("SECRET_API_KEY", "hunter2")
    out = ToolBox(tmp_path).execute("run_python", {"code": "import os; print(os.getenv('SECRET_API_KEY'))"})
    assert "hunter2" not in out


def test_fetch_url_rejects_unsafe_targets(tmp_path):
    tb = ToolBox(tmp_path)
    assert tb.execute("fetch_url", {"url": "file:///etc/passwd"}).startswith("ERROR")
    assert "private" in tb.execute("fetch_url", {"url": "http://127.0.0.1:9/"})


# -------------------------------------------------------------------- agent
def test_agent_completes_task_and_learns(tmp_path):
    llm = FakeLLM(
        planner=[PLAN],
        actor=[
            {"thought": "write", "action": "write_file", "args": {"path": "a.txt", "content": "hi"}},
            {"thought": "done", "action": "finish", "args": {"answer": "Wrote a.txt"}},
        ],
        verifier=[PASS],
        reflector=[{"lessons": ["Prefer write_file for artifacts."]}],
    )
    result = make_agent(tmp_path, llm).run("make a file")
    assert result.success and result.stop_reason == "finished"
    assert (tmp_path / "a.txt").read_text() == "hi"
    assert (tmp_path / "final_answer.md").read_text() == "Wrote a.txt"
    assert "Prefer write_file" in Memory(tmp_path / ".agent_memory.json").lessons_text()
    assert (tmp_path / ".agent_trace.jsonl").is_file()


def test_lessons_are_fed_into_next_run(tmp_path):
    Memory(tmp_path / ".agent_memory.json").add(["Remember the milk."])
    llm = FakeLLM(
        planner=[PLAN],
        actor=[{"thought": "t", "action": "finish", "args": {"answer": "ok"}}],
        verifier=[PASS],
        reflector=[{"lessons": []}],
    )
    # Capture the actor system prompt through a subclass.
    seen = {}

    class Spy(FakeLLM):
        def complete(self, system, messages):
            if "[module: actor]" in system:
                seen["system"] = system
            return super().complete(system, messages)

    spy = Spy(**llm.queues)
    make_agent(tmp_path, spy).run("anything")
    assert "Remember the milk." in seen["system"]


def test_recovers_from_invalid_json(tmp_path):
    llm = FakeLLM(
        planner=[PLAN],
        actor=["I am not JSON", {"thought": "t", "action": "finish", "args": {"answer": "ok"}}],
        verifier=[PASS],
        reflector=[{"lessons": []}],
    )
    result = make_agent(tmp_path, llm).run("goal")
    assert result.success
    second_call_messages = llm.modules("actor")[1][1]
    assert "not valid JSON" in second_call_messages[-1]["content"]


def test_tool_errors_are_fed_back_not_fatal(tmp_path):
    llm = FakeLLM(
        planner=[PLAN],
        actor=[
            {"thought": "t", "action": "read_file", "args": {"path": "missing.txt"}},
            {"thought": "t", "action": "finish", "args": {"answer": "recovered"}},
        ],
        verifier=[PASS],
        reflector=[{"lessons": []}],
    )
    result = make_agent(tmp_path, llm).run("goal")
    assert result.success
    assert "ERROR" in llm.modules("actor")[1][1][-1]["content"]


def test_verifier_rejection_sends_agent_back_to_work(tmp_path):
    llm = FakeLLM(
        planner=[PLAN],
        actor=[
            {"thought": "t", "action": "finish", "args": {"answer": "draft"}},
            {"thought": "t", "action": "finish", "args": {"answer": "better"}},
        ],
        verifier=[{"verdict": "fail", "critique": "Missing the numbers."}, PASS],
        reflector=[{"lessons": []}],
    )
    result = make_agent(tmp_path, llm).run("goal")
    assert result.success and result.answer == "better"
    assert "Missing the numbers." in llm.modules("actor")[1][1][-1]["content"]


def test_budget_exhaustion_forces_best_effort_answer(tmp_path):
    llm = FakeLLM(
        planner=[PLAN],
        actor=[{"thought": "t", "action": "list_files", "args": {}}] * 2,
        finalizer=["partial answer"],
        reflector=[{"lessons": []}],
    )
    result = make_agent(tmp_path, llm, max_steps=2).run("goal")
    assert not result.success
    assert result.stop_reason == "max_steps"
    assert result.answer == "partial answer"


def test_context_compaction_keeps_roles_alternating(tmp_path):
    steps = [{"thought": "x" * 200, "action": "list_files", "args": {}} for _ in range(8)]
    steps.append({"thought": "t", "action": "finish", "args": {"answer": "ok"}})
    llm = FakeLLM(
        planner=[PLAN],
        actor=steps,
        summarizer=["notes"] * 10,
        verifier=[PASS],
        reflector=[{"lessons": []}],
    )
    result = make_agent(tmp_path, llm, max_steps=12, max_context_chars=800).run("goal")
    assert result.success
    assert llm.modules("summarizer"), "compaction should have been triggered"
    for _, messages in llm.modules("actor"):
        roles = [m["role"] for m in messages]
        assert roles[0] == "user" and roles[-1] == "user"
        assert all(a != b for a, b in zip(roles, roles[1:]))
    # the summary must be carried into the opening message
    assert "notes" in llm.modules("actor")[-1][1][0]["content"]
