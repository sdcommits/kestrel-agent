"""Agent core: plan -> act -> observe -> verify -> reflect.

All decisions (what to do, when to replan, when the goal is met, what to remember)
come from the LLM. The code here only runs the loop, executes the tools the model
chooses, enforces budgets and feeds results back.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import prompts
from .llm import LLM, LLMError
from .memory import Memory, TraceLog
from .tools import ToolBox, clip

MAX_BAD_REPLIES = 5


def parse_json_object(text: str) -> dict | None:
    """Extract the first JSON object from a model reply (tolerates fences and chatter)."""
    if not text:
        return None
    candidates = []
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        candidates.append(fence.group(1))
    candidates.append(text)
    decoder = json.JSONDecoder()
    for cand in candidates:
        for match in re.finditer(r"\{", cand):
            try:
                obj, _ = decoder.raw_decode(cand[match.start() :])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def _short(value, limit: int = 200) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _str_list(value) -> list[str]:
    return [str(x) for x in value] if isinstance(value, list) else []


@dataclass
class RunResult:
    goal: str
    answer: str
    success: bool
    stop_reason: str
    steps_used: int
    answer_path: str | None = None
    trace_path: str | None = None


class Agent:
    def __init__(
        self,
        llm: LLM,
        toolbox: ToolBox,
        memory: Memory,
        max_steps: int = 20,
        verify_retries: int = 2,
        max_context_chars: int = 60_000,
        verbose: bool = True,
        trace: TraceLog | None = None,
    ) -> None:
        self.llm = llm
        self.tools = toolbox
        self.memory = memory
        self.max_steps = max_steps
        self.verify_retries = verify_retries
        self.max_context_chars = max_context_chars
        self.verbose = verbose
        self.trace = trace or TraceLog(toolbox.workspace / ".agent_trace.jsonl")

    # ------------------------------------------------------------------ helpers
    def _say(self, text: str) -> None:
        if self.verbose:
            print(text, flush=True)

    @staticmethod
    def _render(messages: list[dict], per_message: int = 1500) -> str:
        return "\n\n".join(f"[{m['role']}]\n{clip(m['content'], per_message)}" for m in messages)

    @staticmethod
    def _digest(journal: list[dict], limit: int = 40) -> str:
        if not journal:
            return "(no tool actions were performed)"
        rows = []
        for item in journal[-limit:]:
            status = "ok" if item["ok"] else "FAILED"
            rows.append(f"{item['step']}. {item['action']} {item['args']} -> {status}: {item['result']}")
        return "\n".join(rows)

    # --------------------------------------------------------------------- plan
    def _plan(self, goal: str) -> dict:
        user = f"Goal:\n{goal}\n\nTools available:\n{self.tools.describe()}"
        raw = self.llm.complete(prompts.PLANNER_SYSTEM, [{"role": "user", "content": user}])
        data = parse_json_object(raw) or {}
        return {
            "objective": str(data.get("objective") or goal),
            "success_criteria": _str_list(data.get("success_criteria")) or ["The goal is fully addressed."],
            "steps": _str_list(data.get("steps")),
        }

    @staticmethod
    def _opening(goal: str, plan: dict, notes: str, max_steps: int) -> str:
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(plan["steps"], 1)) or "(none yet)"
        criteria = "\n".join(f"- {c}" for c in plan["success_criteria"])
        text = (
            f"Current date/time: {datetime.now():%Y-%m-%d %H:%M}\n"
            f"Goal:\n{goal}\n\nObjective: {plan['objective']}\n\n"
            f"Success criteria:\n{criteria}\n\nPlan:\n{steps}\n\n"
            f"You have at most {max_steps} steps. Begin."
        )
        if notes:
            text += f"\n\n## Progress so far (summarised from earlier steps)\n{notes}"
        return text

    # ------------------------------------------------------------ context mgmt
    def _maybe_compact(self, messages: list[dict], state: dict) -> None:
        total = sum(len(m["content"]) for m in messages)
        if total <= self.max_context_chars or len(messages) < 8:
            return
        cut = len(messages) - 6
        while cut < len(messages) and messages[cut]["role"] != "assistant":
            cut += 1
        if cut <= 1 or cut >= len(messages):
            return
        old = messages[1:cut]
        user = (
            f"Previous progress notes:\n{state['notes'] or '(none)'}\n\n"
            f"Older steps to fold in:\n{self._render(old, 2500)}"
        )
        state["notes"] = self.llm.complete(
            prompts.SUMMARIZER_SYSTEM, [{"role": "user", "content": user}]
        ).strip()
        messages[0] = {
            "role": "user",
            "content": self._opening(state["goal"], state["plan"], state["notes"], self.max_steps),
        }
        del messages[1:cut]
        self.trace.log("compact", dropped_messages=len(old))
        self._say("  (context compacted)")

    # ------------------------------------------------------- verify / reflect
    def _verify(self, goal: str, plan: dict, answer: str, journal: list[dict]) -> tuple[bool, str]:
        criteria = "\n".join(f"- {c}" for c in plan["success_criteria"])
        user = (
            f"Goal:\n{goal}\n\nSuccess criteria:\n{criteria}\n\n"
            f"Actions the agent performed:\n{self._digest(journal)}\n\n"
            f"Proposed final answer:\n{clip(answer, 12000)}"
        )
        raw = self.llm.complete(prompts.VERIFIER_SYSTEM, [{"role": "user", "content": user}])
        data = parse_json_object(raw) or {}
        passed = str(data.get("verdict", "pass")).strip().lower() == "pass"
        return passed, str(data.get("critique") or "The reviewer found gaps.")

    def _reflect(self, goal: str, success: bool, stop_reason: str, journal: list[dict]) -> None:
        user = (
            f"Goal:\n{goal}\n\nOutcome: {'success' if success else 'incomplete'} ({stop_reason})\n\n"
            f"Action log:\n{self._digest(journal)}"
        )
        try:
            raw = self.llm.complete(prompts.REFLECTOR_SYSTEM, [{"role": "user", "content": user}])
        except LLMError:
            return
        data = parse_json_object(raw) or {}
        lessons = [x.strip()[:300] for x in _str_list(data.get("lessons"))][:3]
        if lessons:
            self.memory.add(lessons)
            self.trace.log("lessons", lessons=lessons)

    def _finalize(self, state: dict, messages: list[dict], journal: list[dict]) -> str:
        user = (
            f"Goal:\n{state['goal']}\n\nProgress notes:\n{state['notes'] or '(none)'}\n\n"
            f"Actions performed:\n{self._digest(journal)}\n\n"
            f"Most recent transcript:\n{self._render(messages[-6:])}"
        )
        return self.llm.complete(prompts.FINALIZER_SYSTEM, [{"role": "user", "content": user}]).strip()

    # ---------------------------------------------------------------------- run
    def run(self, goal: str) -> RunResult:
        self.trace.log("goal", goal=goal)
        journal: list[dict] = []
        answer, success, stop_reason, step = "", False, "max_steps", 0
        try:
            plan = self._plan(goal)
            self.trace.log("plan", **plan)
            self._say(f"Objective: {plan['objective']}")
            for i, s in enumerate(plan["steps"], 1):
                self._say(f"  plan {i}. {s}")

            state = {"goal": goal, "plan": plan, "notes": ""}
            messages = [{"role": "user", "content": self._opening(goal, plan, "", self.max_steps)}]
            system = prompts.ACTOR_SYSTEM.replace("{{TOOLS}}", self.tools.describe()).replace(
                "{{LESSONS}}", self.memory.lessons_text()
            )
            bad_replies = 0
            verify_rejections = 0

            for step in range(1, self.max_steps + 1):
                self._maybe_compact(messages, state)
                raw = self.llm.complete(system, messages).strip()
                decision = parse_json_object(raw)
                if decision is None or not isinstance(decision.get("action"), str):
                    bad_replies += 1
                    self.trace.log("bad_reply", step=step, raw=raw[:500])
                    if bad_replies >= MAX_BAD_REPLIES:
                        stop_reason = "too_many_invalid_replies"
                        break
                    messages.append({"role": "assistant", "content": clip(raw or "(empty)", 2000)})
                    messages.append(
                        {
                            "role": "user",
                            "content": 'Your reply was not valid JSON with an "action" field. Reply with exactly one JSON object: {"thought": ..., "action": ..., "args": {...}}.',
                        }
                    )
                    continue

                action = decision["action"].strip()
                args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
                thought = str(decision.get("thought", ""))
                self._say(f"\n[step {step}/{self.max_steps}] {_short(thought, 300)}")
                self._say(f"  -> {action} {_short(args, 160)}")
                self.trace.log("decision", step=step, thought=thought, action=action, args=args)
                messages.append({"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)})

                if action == "finish":
                    candidate = str(args.get("answer", "")).strip()
                    if not candidate:
                        obs = 'ERROR: finish needs args {"answer": "<non-empty markdown>"}.'
                    elif verify_rejections < self.verify_retries:
                        passed, critique = self._verify(goal, plan, candidate, journal)
                        self.trace.log("verify", step=step, passed=passed, critique=critique)
                        if passed:
                            answer, success, stop_reason = candidate, True, "finished"
                            self._say("  verifier: pass")
                            break
                        verify_rejections += 1
                        self._say(f"  verifier: fail - {_short(critique, 200)}")
                        obs = (
                            "An independent reviewer rejected your answer:\n"
                            f"{critique}\nFix the issues (use tools if needed), then call finish again."
                        )
                    else:
                        answer, success, stop_reason = candidate, True, "finished_unverified"
                        break
                elif action == "revise_plan":
                    new_steps = _str_list(args.get("steps"))
                    if new_steps:
                        plan["steps"] = new_steps
                        state["plan"] = plan
                    obs = "Plan updated." if new_steps else 'ERROR: revise_plan needs args {"steps": [...]}.'
                    self.trace.log("revise_plan", step=step, steps=new_steps, reason=args.get("reason"))
                else:
                    obs = self.tools.execute(action, args)
                    journal.append(
                        {
                            "step": step,
                            "action": action,
                            "args": _short(args, 120),
                            "result": _short(obs, 160),
                            "ok": not obs.startswith("ERROR"),
                        }
                    )
                    self.trace.log("observation", step=step, action=action, result=obs[:2000])
                    self._say(f"  <- {_short(obs, 240)}")

                remaining = self.max_steps - step
                nudge = ""
                if remaining <= 3:
                    nudge = " Budget almost exhausted: wrap up and call finish soon."
                messages.append(
                    {"role": "user", "content": f"Observation:\n{obs}\n\n({remaining} steps left.{nudge})"}
                )
            else:
                stop_reason = "max_steps"

            if not success:
                answer = self._finalize(state, messages, journal)
        except LLMError as exc:
            stop_reason = f"llm_error: {exc}"
            self._say(f"\nStopped: {stop_reason}")

        answer_path = None
        if answer:
            target = self.tools.workspace / "final_answer.md"
            target.write_text(answer, encoding="utf-8")
            answer_path = str(target)
        if not stop_reason.startswith("llm_error"):
            self._reflect(goal, success, stop_reason, journal)
        self.trace.log("end", success=success, stop_reason=stop_reason, steps=step)
        return RunResult(
            goal=goal,
            answer=answer,
            success=success,
            stop_reason=stop_reason,
            steps_used=step,
            answer_path=answer_path,
            trace_path=str(self.trace.path),
        )
