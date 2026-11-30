"""Tools the agent can use to perceive and act on its environment.

Every tool returns a string observation. Errors are returned as ``ERROR: ...`` strings
(never raised) so the model can read them and adapt.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

MAX_OBSERVATION = 6000
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AutonomousAgent/1.0)"}


class ToolError(Exception):
    """Expected, model-readable failure inside a tool."""


def clip(text: str, limit: int = MAX_OBSERVATION) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} characters]"


class ToolBox:
    def __init__(self, workspace: str | Path, python_timeout: int = 30) -> None:
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.python_timeout = python_timeout
        # name -> (callable, signature, description)
        self._tools = {
            "web_search": (
                self.web_search,
                "web_search(query: str, max_results: int = 6)",
                "Search the web. Returns numbered results with title, URL and snippet.",
            ),
            "fetch_url": (
                self.fetch_url,
                "fetch_url(url: str, max_chars: int = 6000, offset: int = 0)",
                "Download a web page and return its readable text. Use offset to read further.",
            ),
            "read_file": (
                self.read_file,
                "read_file(path: str, max_chars: int = 6000, offset: int = 0)",
                "Read a text file from the workspace.",
            ),
            "write_file": (
                self.write_file,
                "write_file(path: str, content: str, append: bool = False)",
                "Create or overwrite (or append to) a file in the workspace.",
            ),
            "list_files": (
                self.list_files,
                "list_files(path: str = '.')",
                "List files in the workspace (recursive, max 200 entries).",
            ),
            "run_python": (
                self.run_python,
                "run_python(code: str)",
                "Run Python 3 code in the workspace directory. Print results to stdout. "
                f"Times out after {python_timeout}s. Use for math, parsing, data work.",
            ),
        }

    # ------------------------------------------------------------------ registry
    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> str:
        return "\n".join(f"- {sig}: {desc}" for _, sig, desc in self._tools.values())

    def execute(self, name: str, args: dict) -> str:
        if name not in self._tools:
            return f"ERROR: unknown tool '{name}'. Available: {', '.join(self.names)}"
        func = self._tools[name][0]
        try:
            return clip(str(func(**args)))
        except ToolError as exc:
            return f"ERROR: {exc}"
        except TypeError as exc:
            return f"ERROR: bad arguments for {name}: {exc}. Expected {self._tools[name][1]}"
        except Exception as exc:  # keep the loop alive no matter what a tool does
            return f"ERROR: {type(exc).__name__}: {exc}"

    # --------------------------------------------------------------------- files
    def _safe_path(self, path: str) -> Path:
        target = (self.workspace / str(path)).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ToolError("path escapes the workspace; use relative paths inside it")
        return target

    def read_file(self, path: str, max_chars: int = 6000, offset: int = 0) -> str:
        target = self._safe_path(path)
        if not target.is_file():
            raise ToolError(f"no such file: {path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        offset, max_chars = int(offset), int(max_chars)
        chunk = text[offset : offset + max_chars]
        more = len(text) - (offset + len(chunk))
        suffix = f"\n...[{more} more characters; call again with offset={offset + len(chunk)}]" if more > 0 else ""
        return chunk + suffix

    def write_file(self, path: str, content: str, append: bool = False) -> str:
        target = self._safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a" if append else "w", encoding="utf-8") as fh:
            fh.write(str(content))
        return f"{'Appended to' if append else 'Wrote'} {path} ({len(str(content))} characters)"

    def list_files(self, path: str = ".") -> str:
        base = self._safe_path(path)
        if not base.exists():
            raise ToolError(f"no such directory: {path}")
        entries = []
        for item in sorted(base.rglob("*")):
            rel = item.relative_to(self.workspace)
            if any(part.startswith(".") for part in rel.parts) or not item.is_file():
                continue
            entries.append(f"{rel} ({item.stat().st_size} bytes)")
            if len(entries) >= 200:
                entries.append("...[more files not shown]")
                break
        return "\n".join(entries) or "(no files)"

    # ----------------------------------------------------------------------- web
    def web_search(self, query: str, max_results: int = 6) -> str:
        resp = requests.get(
            "https://html.duckduckgo.com/html/", params={"q": query}, headers=HEADERS, timeout=20
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        results = []
        for block in soup.select("div.result"):
            link = block.select_one("a.result__a")
            if not link:
                continue
            href = link.get("href", "")
            if "uddg=" in href:
                href = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
            snippet = block.select_one(".result__snippet")
            results.append(
                f"{len(results) + 1}. {link.get_text(strip=True)}\n   {href}\n"
                f"   {snippet.get_text(' ', strip=True) if snippet else ''}"
            )
            if len(results) >= int(max_results):
                break
        return "\n".join(results) or "No results found. Try different keywords."

    @staticmethod
    def _check_public_url(url: str) -> None:
        parts = urlparse(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ToolError("only absolute http(s) URLs are allowed")
        try:
            infos = socket.getaddrinfo(parts.hostname, None)
        except socket.gaierror as exc:
            raise ToolError(f"cannot resolve host: {exc}") from exc
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise ToolError("refusing to fetch a private or internal address")

    def fetch_url(self, url: str, max_chars: int = 6000, offset: int = 0) -> str:
        current = str(url)
        for _ in range(4):  # follow a few redirects, re-validating each hop
            self._check_public_url(current)
            resp = requests.get(current, headers=HEADERS, timeout=20, allow_redirects=False)
            if resp.is_redirect and resp.headers.get("Location"):
                current = urljoin(current, resp.headers["Location"])
                continue
            break
        else:
            raise ToolError("too many redirects")
        resp.raise_for_status()
        ctype = resp.headers.get("Content-Type", "")
        if "html" in ctype or "xml" in ctype or not ctype:
            soup = BeautifulSoup(resp.text[:1_000_000], "html.parser")
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
                tag.decompose()
            lines = (ln.strip() for ln in soup.get_text("\n").splitlines())
            text = "\n".join(ln for ln in lines if ln)
        elif ctype.startswith("text/") or "json" in ctype:
            text = resp.text
        else:
            raise ToolError(f"unsupported content type: {ctype}")
        offset, max_chars = int(offset), int(max_chars)
        chunk = text[offset : offset + max_chars]
        more = len(text) - (offset + len(chunk))
        suffix = f"\n...[{more} more characters; call again with offset={offset + len(chunk)}]" if more > 0 else ""
        return chunk + suffix

    # ---------------------------------------------------------------------- code
    def run_python(self, code: str) -> str:
        """Run code in a subprocess (timeout, workspace cwd, API keys stripped).

        This is NOT a hardened sandbox; run the agent in a container for untrusted goals.
        """
        env = {k: v for k, v in os.environ.items() if not k.upper().endswith(("_API_KEY", "_TOKEN"))}
        env["PYTHONIOENCODING"] = "utf-8"
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "snippet.py"
            script.write_text(str(code), encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-u", str(script)],
                    cwd=self.workspace,
                    capture_output=True,
                    text=True,
                    timeout=self.python_timeout,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                raise ToolError(f"execution timed out after {self.python_timeout}s") from None
        out = proc.stdout
        if proc.stderr:
            out += f"\n[stderr]\n{proc.stderr}"
        return f"[exit code {proc.returncode}]\n{out}".strip()
