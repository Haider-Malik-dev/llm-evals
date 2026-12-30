import asyncio
import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol

import anthropic

from llmevals.pricing import estimate_cost

DEFAULT_MODEL = "claude-opus-5-5"

Effort = Literal["low", "medium", "high", "xhigh", "max"]

# Opting in means a policy refusal is retried on a fallback model inside the same API call,
# so a single over-cautious decline doesn't show up as a failed case.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def default_model() -> str:
    return os.environ.get("LLM_MODEL") or DEFAULT_MODEL


@dataclass(frozen=True)
class Request:
    model: str
    prompt: str
    system: str | None = None
    max_tokens: int = 4096
    effort: str = "medium"
    output_schema: dict[str, Any] | None = None
    sample: int = 1  # not sent; a second try has to be a new answer, not the cached first one

    def cache_key(self) -> str:
        parts = asdict(self)
        if self.sample == 1:
            del parts["sample"]  # the key that caches from before `--repeat` have
        payload = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class Completion:
    text: str
    model: str
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    refusal_category: str | None = None
    cached: bool = False

    @property
    def cost_usd(self) -> float | None:
        return estimate_cost(self.model, self.input_tokens, self.output_tokens)


class ProviderError(Exception):
    """A call that failed after the SDK's own retries. `kind` is a short label for reports."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind


class Provider(Protocol):
    name: str

    async def complete(self, request: Request) -> Completion: ...


class ClaudeProvider:
    name = "claude"

    def __init__(self, client: anthropic.AsyncAnthropic | None = None) -> None:
        self.client = client or anthropic.AsyncAnthropic()

    async def complete(self, request: Request) -> Completion:
        output_config: dict[str, Any] = {"effort": request.effort}
        if request.output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.output_schema}
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
            "output_config": output_config,
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if request.system:
            params["system"] = request.system

        started = time.perf_counter()
        # Subclasses first: RateLimitError is an APIStatusError, APITimeoutError a connection error.
        try:
            response = await self.client.beta.messages.create(**params)
        except anthropic.RateLimitError as exc:
            raise ProviderError("rate_limited", exc.message) from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"http_{exc.status_code}", exc.message) from exc
        except anthropic.APITimeoutError as exc:
            raise ProviderError("timeout", str(exc)) from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError("connection", str(exc)) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        # Thinking blocks can come before the answer; only text blocks are the output.
        text = "".join(block.text for block in response.content if block.type == "text")
        category = None
        if response.stop_reason == "refusal" and response.stop_details is not None:
            category = response.stop_details.category
        return Completion(
            text=text,
            model=response.model,
            stop_reason=response.stop_reason,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency_ms,
            refusal_category=category,
        )


def _digest(request: Request) -> int:
    return int(request.cache_key()[:12], 16)


def fake_response(request: Request) -> str:
    """Canned output that only depends on the request, so runs are reproducible offline."""
    digest = _digest(request)
    if request.output_schema is not None:
        # The judge is the only structured-output caller, so answer in its shape.
        return json.dumps({"reasoning": "Fake verdict for offline runs.", "score": digest % 5 + 1})
    return f"Fake answer {digest % 1000}."


class FakeProvider:
    """Deterministic stand-in for Claude, used by the tests and `--provider fake`."""

    name = "fake"

    def __init__(
        self,
        respond: Callable[[Request], str | Completion] = fake_response,
        delay_ms: float = 0.0,
    ) -> None:
        self.respond = respond
        self.delay_ms = delay_ms
        self.calls: list[Request] = []

    async def complete(self, request: Request) -> Completion:
        self.calls.append(request)
        # Vary the delay per request so latency percentiles in demo reports aren't all identical.
        delay = self.delay_ms * (0.5 + (_digest(request) % 100) / 100)
        if delay:
            await asyncio.sleep(delay / 1000)
        result = self.respond(request)
        if isinstance(result, Completion):
            return result
        prompt_chars = len(request.prompt) + len(request.system or "")
        return Completion(
            text=result,
            model=request.model,
            stop_reason="end_turn",
            input_tokens=prompt_chars // 4 + 1,
            output_tokens=len(result) // 4 + 1,
            latency_ms=delay,
        )


def make_provider(name: str) -> Provider:
    if name == "claude":
        client = anthropic.AsyncAnthropic()
        # Without this check a missing key turns into one identical error per case.
        if not (client.api_key or client.auth_token or client.credentials):
            raise ProviderError("auth", "no Anthropic credentials found; set ANTHROPIC_API_KEY")
        return ClaudeProvider(client)
    if name == "fake":
        return FakeProvider(delay_ms=40)
    raise ValueError(f"unknown provider '{name}'")
