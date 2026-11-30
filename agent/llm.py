"""Thin provider-agnostic LLM wrapper (Anthropic or OpenAI).

The agent talks to the model through a single method, ``complete(system, messages)``,
and uses a plain-text JSON protocol for actions. That keeps the agent independent of
any one vendor's native tool-calling format.
"""

from __future__ import annotations

import os
import time

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",
}


class LLMError(RuntimeError):
    """Raised when the model cannot be reached or configured."""


class LLM:
    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> None:
        self.provider = (provider or os.getenv("LLM_PROVIDER") or self._detect_provider()).lower()
        if self.provider not in DEFAULT_MODELS:
            raise LLMError(
                f"Unsupported provider '{self.provider}'. Choose one of: {', '.join(DEFAULT_MODELS)}."
            )
        self.model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS[self.provider]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = self._build_client()

    @staticmethod
    def _detect_provider() -> str:
        if os.getenv("ANTHROPIC_API_KEY"):
            return "anthropic"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        raise LLMError(
            "No API key found. Set ANTHROPIC_API_KEY or OPENAI_API_KEY (see .env.example)."
        )

    def _build_client(self):
        try:
            if self.provider == "anthropic":
                import anthropic

                return anthropic.Anthropic()
            import openai

            return openai.OpenAI()
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise LLMError(
                f"The '{self.provider}' SDK is not installed. Run: pip install -r requirements.txt"
            ) from exc
        except Exception as exc:  # missing/invalid key raised by the SDK constructor
            raise LLMError(f"Could not initialise the {self.provider} client: {exc}") from exc

    def complete(self, system: str, messages: list[dict], retries: int = 3) -> str:
        """Return the model's text reply. Retries transient failures with backoff."""
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                return self._call(system, messages)
            except Exception as exc:  # network errors, rate limits, 5xx ...
                last_error = exc
                if attempt < retries - 1:
                    time.sleep(2**attempt)
        raise LLMError(f"LLM call failed after {retries} attempts: {last_error}") from last_error

    def _call(self, system: str, messages: list[dict]) -> str:
        if self.provider == "anthropic":
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system,
                messages=messages,
            )
            return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system}, *messages],
        )
        return resp.choices[0].message.content or ""
