"""Persistent lessons (long-term memory) and a JSONL trace of every run."""

from __future__ import annotations

import json
import time
from pathlib import Path


class Memory:
    """Stores short, reusable lessons the agent distilled from earlier runs."""

    MAX_LESSONS = 50

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.lessons: list[dict] = []
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.lessons = [x for x in data.get("lessons", []) if isinstance(x, dict) and "text" in x]
            except (json.JSONDecodeError, OSError):
                self.lessons = []

    def lessons_text(self, limit: int = 8) -> str:
        recent = self.lessons[-limit:]
        return "\n".join(f"- {item['text']}" for item in recent) if recent else "(none yet)"

    def add(self, texts: list[str]) -> None:
        known = {item["text"].lower() for item in self.lessons}
        for text in texts:
            text = text.strip()
            if text and text.lower() not in known:
                self.lessons.append({"text": text, "added": time.strftime("%Y-%m-%d %H:%M:%S")})
                known.add(text.lower())
        self.lessons = self.lessons[-self.MAX_LESSONS :]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"lessons": self.lessons}, indent=2), encoding="utf-8")


class TraceLog:
    """Append-only JSONL log: one line per event, useful for auditing the agent."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **data) -> None:
        record = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **data}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
