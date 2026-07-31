"""LLM provider abstraction.

One interface over OpenAI, Anthropic and Ollama, plus a no-key mode.

The no-key mode is not a stub. It routes questions to the same tools by keyword
and renders the results with templates. So the copilot answers real questions
with real numbers before any API key exists, and a dead network or an expired
key during the demo degrades the prose, not the answer.

Demos die on dependencies. This one has none that are fatal.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


KEY_NAMES = (
    "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "GEMINI_MODEL", "GROQ_MODEL", "OPENAI_MODEL", "OLLAMA_MODEL",
    "OLLAMA_HOST", "LLM_PROVIDER",
)


def _load_streamlit_secrets() -> None:
    """Bridge Streamlit Cloud's secrets store into the environment.

    There is no .env on a deployed container -- Streamlit Cloud injects secrets
    through st.secrets instead. Without this bridge the app deploys fine, finds
    no key, and silently drops to template mode: working, but visibly less
    impressive than it was locally, with nothing on screen explaining why.

    Wrapped defensively because importing streamlit outside a script run, or
    with no secrets configured at all, raises rather than returning empty.
    """
    try:
        import streamlit as st

        secrets = st.secrets
    except Exception:
        return

    for name in KEY_NAMES:
        try:
            value = secrets[name]
        except Exception:
            continue
        if value:
            os.environ.setdefault(name, str(value).strip())


def _load_dotenv() -> None:
    """Read .env without requiring python-dotenv, then Streamlit secrets.

    Local .env wins: someone debugging on their own machine should not be
    silently overridden by a deployed secret, and os.environ.setdefault means
    whichever source is read first takes precedence.
    """
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))

    _load_streamlit_secrets()


_load_dotenv()


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


class LLMProvider:
    """Base interface."""

    name = "none"
    available = False
    supports_tools = False

    def complete(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError

    def describe(self) -> str:
        return f"{self.name} ({'available' if self.available else 'unavailable'})"


class OpenAIProvider(LLMProvider):
    """OpenAI, and anything speaking its API.

    Groq and Google both publish OpenAI-compatible endpoints, so the same
    client covers all three -- only the base URL and model name change. That
    matters here because both offer a free tier with no card required, which
    is the difference between this demo having a language layer or not.
    """

    name = "openai"
    supports_tools = True
    env_key = "OPENAI_API_KEY"
    base_url: str | None = None
    default_model = "gpt-4o-mini"

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get(f"{self.name.upper()}_MODEL") or self.default_model
        self.available = False
        self._client = None
        key = os.environ.get(self.env_key)
        if not key:
            return
        try:
            from openai import OpenAI

            kwargs = {"api_key": key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
            self.available = True
        except Exception:
            self.available = False

    def complete(self, system, messages, tools=None) -> LLMResponse:
        payload = [{"role": "system", "content": system}] + messages
        kwargs: dict[str, Any] = {"model": self.model, "messages": payload}
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
                for t in tools
            ]
        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message
        calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments or "{}"),
            )
            for tc in (choice.tool_calls or [])
        ]
        return LLMResponse(text=choice.content or "", tool_calls=calls)


class GroqProvider(OpenAIProvider):
    """Groq -- free tier, no credit card, and very fast.

    Get a key at https://console.groq.com/keys with a Google or GitHub login.
    """

    name = "groq"
    env_key = "GROQ_API_KEY"
    base_url = "https://api.groq.com/openai/v1"
    default_model = "llama-3.3-70b-versatile"


class GeminiProvider(OpenAIProvider):
    """Google Gemini via its OpenAI-compatible endpoint.

    Free tier, no credit card. Get a key at https://aistudio.google.com/apikey
    with any Google account.
    """

    name = "gemini"
    env_key = "GEMINI_API_KEY"
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    default_model = "gemini-2.0-flash"


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    supports_tools = True

    def __init__(self, model: str = "claude-sonnet-4-5"):
        self.model = model
        self.available = False
        self._client = None
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return
        try:
            import anthropic

            self._client = anthropic.Anthropic(api_key=key)
            self.available = True
        except Exception:
            self.available = False

    def complete(self, system, messages, tools=None) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1200,
            "system": system,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t.get("parameters", {"type": "object", "properties": {}}),
                }
                for t in tools
            ]
        resp = self._client.messages.create(**kwargs)
        text_parts, calls = [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        return LLMResponse(text="\n".join(text_parts), tool_calls=calls)


class OllamaProvider(LLMProvider):
    """Local models. Free, private, weaker at tool-calling."""

    name = "ollama"
    supports_tools = True

    def __init__(self, model: str = "llama3.1", host: str = "http://localhost:11434"):
        self.model = os.environ.get("OLLAMA_MODEL", model)
        self.host = os.environ.get("OLLAMA_HOST", host)
        self.available = False
        try:
            import urllib.request

            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=1.5):
                self.available = True
        except Exception:
            self.available = False

    def complete(self, system, messages, tools=None) -> LLMResponse:
        import urllib.request

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + messages,
            "stream": False,
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
                for t in tools
            ]
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as fh:
            data = json.loads(fh.read())
        msg = data.get("message", {})
        calls = [
            ToolCall(
                id=f"call_{i}",
                name=tc["function"]["name"],
                arguments=tc["function"].get("arguments", {}) or {},
            )
            for i, tc in enumerate(msg.get("tool_calls", []) or [])
        ]
        return LLMResponse(text=msg.get("content", ""), tool_calls=calls)


class FallbackProvider(LLMProvider):
    """Tries each configured provider in turn until one actually answers.

    Selecting a provider by "is a key present?" is not enough. A key can be
    present and the call still fail -- rate limits, quota exhaustion, an expired
    key, a model unavailable on that tier, a dropped network. All of those
    happen at CALL time, long after selection.

    This is the difference between a demo that survives a rate limit and one
    that dies in front of someone. Configure a second free provider and the
    failover is invisible.
    """

    name = "fallback"
    supports_tools = True

    # Errors worth trying the next provider for. A malformed request would fail
    # identically everywhere, so it is not retried.
    RETRY_SIGNALS = (
        "429", "rate", "quota", "exhaust", "overload", "capacity",
        "503", "502", "500", "timeout", "connection", "unavailable",
        "401", "403", "invalid api key", "unauthorized", "permission",
        "not found", "does not exist", "model",
    )

    # After a provider fails, stop trying it for this long. Without this, a
    # rate-limited first provider is re-attempted on every single message and
    # every answer pays for a doomed network round-trip. The copilot would feel
    # broken even though it works.
    COOLDOWN_SECONDS = 300.0

    def __init__(self, providers: list[LLMProvider]):
        self.providers = [p for p in providers if p.available]
        self.available = bool(self.providers)
        self.active: LLMProvider | None = self.providers[0] if self.providers else None
        self.failures: list[str] = []
        self._benched: dict[str, float] = {}   # provider name -> time it may retry

    def _usable(self) -> list[LLMProvider]:
        """Providers not currently sitting out a cooldown.

        If every one is benched, ignore the bench and try them all again --
        a stale cooldown must never be the reason there is no answer at all.
        """
        now = time.monotonic()
        fresh = [p for p in self.providers if self._benched.get(p.name, 0.0) <= now]
        return fresh or self.providers

    @property
    def model(self) -> str:
        return getattr(self.active, "model", "n/a") if self.active else "n/a"

    def describe(self) -> str:
        now = time.monotonic()
        names = " -> ".join(
            f"{p.name}(cooling down)" if self._benched.get(p.name, 0.0) > now else p.name
            for p in self.providers
        )
        return f"{names or 'none'} (active: {self.active.name if self.active else 'none'})"

    def complete(self, system, messages, tools=None) -> LLMResponse:
        last_error: Exception | None = None

        for provider in self._usable():
            try:
                resp = provider.complete(system, messages, tools)
                self.active = provider
                self._benched.pop(provider.name, None)   # it works again
                return resp
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                detail = str(exc).lower()
                self.failures.append(f"{provider.name}: {type(exc).__name__}")
                self._benched[provider.name] = time.monotonic() + self.COOLDOWN_SECONDS
                if not any(sig in detail for sig in self.RETRY_SIGNALS):
                    # A request the next provider would reject the same way.
                    raise
                continue

        if last_error:
            raise last_error
        raise RuntimeError("No language provider is configured.")


class NullProvider(LLMProvider):
    """No API key. The copilot falls back to deterministic keyword routing."""

    name = "none"
    available = False
    supports_tools = False

    def complete(self, system, messages, tools=None) -> LLMResponse:
        return LLMResponse(text="")


def get_provider(preferred: str | None = None) -> LLMProvider:
    """Pick a provider.

    Order: explicit preference -> whichever has credentials -> null.
    """
    candidates = {
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
        "groq": GroqProvider,
        "gemini": GeminiProvider,
        "ollama": OllamaProvider,
    }
    preferred = preferred or os.environ.get("LLM_PROVIDER")

    if preferred and preferred.lower() in candidates:
        provider = candidates[preferred.lower()]()
        if provider.available:
            return provider

    # Build the whole chain rather than picking one. Free-tier providers come
    # first -- someone with both a free and a paid key almost certainly wants
    # the free one for a demo -- and a rate limit on the first simply moves to
    # the next instead of failing.
    chain = [cls() for cls in (GeminiProvider, GroqProvider, OllamaProvider,
                               OpenAIProvider, AnthropicProvider)]
    chain = [p for p in chain if p.available]

    if not chain:
        return NullProvider()
    if len(chain) == 1:
        return chain[0]
    return FallbackProvider(chain)


def provider_status() -> dict[str, bool]:
    return {
        "gemini (free)": bool(os.environ.get("GEMINI_API_KEY")),
        "groq (free)": bool(os.environ.get("GROQ_API_KEY")),
        "ollama (local)": OllamaProvider().available,
        "openai": bool(os.environ.get("OPENAI_API_KEY")),
        "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }


if __name__ == "__main__":
    print("Provider status:")
    for name, ok in provider_status().items():
        print(f"  {name:<12} {'configured' if ok else 'not configured'}")
    active = get_provider()
    print(f"\nActive: {active.describe()}")
    if not active.available:
        print("\nNo language model configured. Everything still runs -- you lose")
        print("machine-type inference and fluent copilot prose, not any numbers.")
        print("\nFREE options, no credit card:")
        print("  GEMINI_API_KEY=...    https://aistudio.google.com/apikey")
        print("  GROQ_API_KEY=...      https://console.groq.com/keys")
        print("  (or run Ollama locally -- no account at all)")
        print("\nPaid:")
        print("  OPENAI_API_KEY=sk-...")
        print("  ANTHROPIC_API_KEY=sk-ant-...")
