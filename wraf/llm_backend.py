from __future__ import annotations

from typing import Protocol, runtime_checkable

from .utils import env_optional, env_str, estimate_tokens


def _emit_llm(level: str, msg: str) -> None:
    """Best-effort structured log of full LLM prompt/response to the LogBus."""
    try:
        from .log_bus import emit

        emit("llm", level, msg)
    except Exception:  # logging must never break the LLM call
        pass


class LLMBackendError(RuntimeError):
    """Raised when an LLM backend fails to produce a usable response."""


@runtime_checkable
class LLMBackend(Protocol):
    """Swappable LLM interface. A new backend = new concrete class + config."""

    def generate(self, system: str, user: str) -> str: ...


class OllamaBackend:
    """LLM backend backed by the Ollama Python client (local daemon or Cloud).

    Works with Ollama Cloud models (e.g. ``kimi-k2.7-code:cloud``):
    - via the local daemon at localhost after ``ollama signin`` (default), or
    - directly against https://ollama.com by setting ``WRAF_OLLAMA_HOST`` and
      ``WRAF_OLLAMA_API_KEY``.
    """

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 600.0,
    ) -> None:
        self.model = model or env_str("WRAF_OLLAMA_MODEL", "gpt-oss:120b")
        self.host = host or env_optional("WRAF_OLLAMA_HOST")
        self.api_key = api_key or env_optional("WRAF_OLLAMA_API_KEY")
        self.timeout = float(timeout)

        try:
            from ollama import Client
        except ImportError as exc:  # pragma: no cover - import guard
            raise LLMBackendError(
                "The 'ollama' package is required. Install it with: pip install ollama"
            ) from exc

        kwargs: dict = {"timeout": self.timeout}
        if self.host:
            kwargs["host"] = self.host
        if self.api_key:
            kwargs["headers"] = {"Authorization": f"Bearer {self.api_key}"}
        self._client = Client(**kwargs)
        print(f"[llm] backend=ollama model={self.model} host={self.host or 'local-daemon'}")

    def generate(self, system: str, user: str) -> str:
        _emit_llm("DEBUG", f"PROMPT \u25b6 model={self.model}\n--- system ---\n{system}\n--- user ---\n{user}")
        try:
            response = self._client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except Exception as exc:  # ollama.ResponseError / httpx connection errors
            raise LLMBackendError(f"Ollama chat failed (model={self.model}): {exc}") from exc

        text = self._extract_content(response)
        if not text:
            raise LLMBackendError(f"Empty response from Ollama model {self.model}")
        _emit_llm("DEBUG", f"RESPONSE \u25c0 model={self.model}\n{text}")
        print(f"[llm] model={self.model} ~tokens={estimate_tokens(text)}")
        return text

    @staticmethod
    def _extract_content(response) -> str:
        message = getattr(response, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if content:
                return str(content)
        if isinstance(response, dict):
            return str((response.get("message") or {}).get("content", "") or "")
        return ""


def build_backend(model: str | None = None) -> LLMBackend:
    """Construct the configured LLM backend (Ollama local daemon or Cloud).

    ``model`` optionally overrides ``WRAF_OLLAMA_MODEL`` for a single backend
    instance, letting callers select a per-task model (e.g. ``WRAF_CHAT_MODEL``
    or ``WRAF_CODE_MODEL``) without changing global config. ``None`` keeps the
    existing default behaviour, so all current call sites are unaffected.
    """
    return OllamaBackend(model=model)
