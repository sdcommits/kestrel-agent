#!/usr/bin/env python3
"""Command-line entry point for the autonomous agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent import Agent, LLM, LLMError, Memory, ToolBox


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run an autonomous, goal-driven LLM agent.")
    p.add_argument("goal", nargs="?", help="The goal in natural language (or use --goal-file).")
    p.add_argument("--goal-file", help="Read the goal from a text file.")
    p.add_argument("--workspace", default="workspace", help="Directory the agent may read/write (default: ./workspace).")
    p.add_argument("--max-steps", type=int, default=20, help="Maximum agent steps (default: 20).")
    p.add_argument("--provider", choices=["anthropic", "openai"], help="LLM provider (default: auto-detect from env).")
    p.add_argument("--model", help="Model name (default depends on provider; or set LLM_MODEL).")
    p.add_argument("--python-timeout", type=int, default=30, help="Seconds allowed per run_python call.")
    p.add_argument("--no-verify", action="store_true", help="Skip the independent answer-review step.")
    p.add_argument("--quiet", action="store_true", help="Do not print step-by-step progress.")
    return p


def main(argv: list[str] | None = None) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    args = build_parser().parse_args(argv)
    if args.goal_file:
        goal = Path(args.goal_file).read_text(encoding="utf-8").strip()
    elif args.goal:
        goal = args.goal.strip()
    else:
        goal = input("Goal> ").strip()
    if not goal:
        print("No goal given.", file=sys.stderr)
        return 2

    try:
        llm = LLM(provider=args.provider, model=args.model)
    except LLMError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    toolbox = ToolBox(args.workspace, python_timeout=args.python_timeout)
    memory = Memory(toolbox.workspace / ".agent_memory.json")
    agent = Agent(
        llm,
        toolbox,
        memory,
        max_steps=args.max_steps,
        verify_retries=0 if args.no_verify else 2,
        verbose=not args.quiet,
    )

    result = agent.run(goal)
    print("\n" + "=" * 70)
    print(f"Status: {'SUCCESS' if result.success else 'INCOMPLETE'} ({result.stop_reason}) in {result.steps_used} steps")
    if result.answer_path:
        print(f"Answer saved to: {result.answer_path}")
    print(f"Trace: {result.trace_path}")
    print("=" * 70)
    print(result.answer or "(no answer produced)")
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
