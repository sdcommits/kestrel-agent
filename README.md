# Autonomous Goal-Driven Agent

An LLM-driven agent that takes a goal in plain English, plans, uses tools to perceive and act on its environment (web, files, code), checks its own work, and learns from each run. It runs with no human in the loop: it makes assumptions instead of asking questions, recovers from tool failures, and stops on its own.

Nothing is hard-coded: every decision (the plan, which tool to call, when to replan, whether the work is good enough, what to remember) is made by the LLM. The code only runs the loop, executes the tools the model picks, and enforces budgets and safety limits.

## How it works

```
 goal ──► Planner ──► objective + success criteria + steps
                         │
                         ▼
        ┌──────────► Actor (LLM) ──► {"thought", "action", "args"}
        │                │
        │     tool call  │  revise_plan   finish
        │                ▼                  │
        │       Environment (tools)         ▼
        │       web · files · python     Verifier (independent LLM call)
        │                │                  │ fail: critique goes back to Actor
        └─ observation ◄─┘                  │ pass
                                            ▼
                                  final_answer.md ──► Reflector ──► lessons saved
```

| Capability | Implementation |
|---|---|
| **Perceive** | Tool observations: web search, page fetch, file read/list, Python output. Errors are fed back as observations so the model can adapt. |
| **Reason** | Planner produces success criteria and steps. The Actor emits one JSON action per turn with a short `thought`, and may call `revise_plan` mid-run. |
| **Act** | `web_search`, `fetch_url`, `read_file`, `write_file`, `list_files`, `run_python`. |
| **Self-check** | A separate Verifier call reviews the final answer against the success criteria and the log of actions actually performed. Rejections send the agent back to work (up to 2 times). |
| **Remember** | Short-term: the conversation, compacted by the LLM into progress notes when it grows large. Long-term: after each run a Reflector distils up to 3 reusable lessons into `workspace/.agent_memory.json`, which are loaded into the next run. |
| **Stay bounded** | Step budget, per-call timeouts, output truncation, a "wrap up" nudge near the limit, and a forced best-effort answer if the budget runs out. |
| **Audit** | Every plan, decision, observation, verdict and lesson is appended to `workspace/.agent_trace.jsonl`. |

The model talks via a plain JSON protocol rather than a vendor's native tool-calling, so any provider can be plugged in by implementing `LLM.complete(system, messages)`.

## Installation

Requires Python 3.10+.

```bash
git clone <your-repo-url> autonomous-agent
cd autonomous-agent

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then put ONE API key in .env
```

`.env` needs either `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`. The provider is detected from whichever is set (override with `--provider` or `LLM_PROVIDER`). Default models are `claude-sonnet-5-5` and `gpt-4o-mini`; override with `--model` or `LLM_MODEL`.

## Usage

```bash
python main.py "Research the three most popular Python web frameworks, compare them on performance, learning curve and ecosystem, and save a one-page comparison to comparison.md"
```

Other examples:

```bash
python main.py "Fetch https://example.com, count the words on the page with Python, and report the number"
python main.py --goal-file goal.txt --max-steps 30
python main.py --quiet --no-verify "Write and test a Python function that validates IPv4 addresses; save it as ipv4.py"
```

Options: `--workspace DIR` (default `./workspace`), `--max-steps N` (default 20), `--provider`, `--model`, `--python-timeout SECONDS`, `--no-verify`, `--quiet`.

Outputs, all inside the workspace:
- `final_answer.md`: the agent's final answer
- any files the agent created for the task
- `.agent_trace.jsonl`: full audit trail
- `.agent_memory.json`: lessons carried over to future runs

The exit code is 0 on a verified finish, 1 if the run ended incomplete, 2 on configuration errors.

## Tests

```bash
pytest
```

The tests use a scripted stand-in for the LLM solely to check the surrounding machinery (JSON parsing, workspace sandbox, loop control, verification, compaction, budgets). The agent itself contains no canned responses.

## Project layout

```
main.py              CLI entry point
agent/core.py        plan -> act -> observe -> verify -> reflect loop
agent/prompts.py     system prompts for planner, actor, verifier, reflector, summarizer
agent/tools.py       tool implementations and workspace sandbox
agent/llm.py         Anthropic / OpenAI wrapper with retry
agent/memory.py      long-term lessons and JSONL trace
tests/test_agent.py  harness tests
```

## Safety notes and limitations

- File tools are confined to the workspace directory; `fetch_url` rejects non-HTTP(S) schemes and private/loopback addresses (re-checked on every redirect).
- `run_python` executes in a subprocess with a timeout and with `*_API_KEY` / `*_TOKEN` variables removed, but it is **not a hardened sandbox**. For untrusted goals, run the agent inside a container or VM.
- `web_search` scrapes DuckDuckGo's HTML endpoint, which can rate-limit or change layout. If it fails, the agent sees the error and falls back to other strategies; swapping in a search API only means editing `ToolBox.web_search`.
- Answer quality depends on the model. The verifier reduces unsupported claims but cannot guarantee correctness.
- Adding a tool: write a method on `ToolBox` that returns a string and register it in `_tools` with a signature and description. The model discovers it automatically.
