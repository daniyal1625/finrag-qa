"""Thin wrapper over a local Ollama daemon (no cloud, no API keys).

If Ollama is not running we raise :class:`LLMUnavailable` with the exact reason and the
command to fix it. Callers decide whether to fall back to extractive answering.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from finrag.config import Settings

logger = logging.getLogger("finrag.llm")


class LLMUnavailable(RuntimeError):
    """Raised when the local Ollama daemon or the requested model is missing."""


def normalize_model_name(name: str) -> str:
    """Ollama treats a bare name as ``:latest``; normalise for comparison."""
    cleaned = name.strip()
    return cleaned if ":" in cleaned else f"{cleaned}:latest"


def model_is_installed(installed: Iterable[str], wanted: str) -> bool:
    """Exact-tag match (``qwen2.5:3b`` is NOT ``qwen2.5:3b-instruct``)."""
    target = normalize_model_name(wanted)
    return target in {normalize_model_name(name) for name in installed}


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_seconds: float | None = None


class OllamaLLM:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import ollama

            self._client = ollama.Client(host=self.settings.models.ollama_host)
        return self._client

    def available(self) -> tuple[bool, str]:
        """Check the daemon and that the configured model is pulled (exact tag)."""
        try:
            listed = self.client.list()
        except Exception as exc:
            return False, (
                f"cannot reach Ollama at {self.settings.models.ollama_host}: "
                f"{type(exc).__name__}: {exc}. Start it with `ollama serve`."
            )
        names = {
            str(getattr(model, "model", None) or getattr(model, "name", None) or model)
            for model in (getattr(listed, "models", None) or [])
        }
        wanted = self.settings.models.llm
        if names and not model_is_installed(names, wanted):
            return False, (
                f"model {wanted!r} is not pulled. Run `ollama pull {wanted}` "
                f"(installed: {sorted(names)})"
            )
        return True, "ok"

    def _chat(
        self,
        messages: list[dict[str, str]],
        options: dict[str, Any],
        *,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        """Shared chat path for free-form and structured (grammar-mode) calls."""
        ok, reason = self.available()
        if not ok:
            raise LLMUnavailable(reason)

        kwargs: dict[str, Any] = {
            "model": self.settings.models.llm,
            "messages": messages,
            "options": options,
        }
        if response_format is not None:
            kwargs["format"] = response_format
        start = time.perf_counter()
        try:
            response = self.client.chat(**kwargs)
        except Exception as exc:
            raise LLMUnavailable(f"Ollama chat failed: {type(exc).__name__}: {exc}") from exc
        return self._result(response, time.perf_counter() - start)

    def _result(self, response: Any, elapsed: float) -> ChatResult:
        message = getattr(response, "message", None)
        text = getattr(message, "content", None) or (
            response.get("message", {}).get("content", "") if isinstance(response, dict) else ""
        )
        return ChatResult(
            text=str(text).strip(),
            model=self.settings.models.llm,
            prompt_tokens=getattr(response, "prompt_eval_count", None),
            completion_tokens=getattr(response, "eval_count", None),
            total_seconds=elapsed,
        )

    def chat(self, system: str, prompt: str) -> ChatResult:
        """Free-form chat, unchanged: consumes config's num_predict / num_ctx."""
        options = {
            "temperature": self.settings.models.temperature,
            "seed": self.settings.models.seed,
            "num_predict": self.settings.models.num_predict,
            "num_ctx": self.settings.models.num_ctx,
        }
        return self._chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            options,
        )

    def chat_structured(
        self,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        *,
        num_ctx: int,
        num_predict: int,
    ) -> ChatResult:
        """Ollama JSON-schema (grammar-mode) chat with explicit generation options."""
        options = {
            "temperature": float(self.settings.models.temperature),
            "seed": int(self.settings.models.seed),
            "num_predict": int(num_predict),
            "num_ctx": int(num_ctx),
        }
        return self._chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            options,
            response_format=schema,
        )

    def warmup(self, *, num_ctx: int = 512, num_predict: int = 1) -> ChatResult:
        """Load the model with a trivial call so the first timed answer is not a cold start."""
        options = {
            "temperature": float(self.settings.models.temperature),
            "seed": int(self.settings.models.seed),
            "num_predict": int(num_predict),
            "num_ctx": int(num_ctx),
        }
        return self._chat([{"role": "user", "content": "ping"}], options)
