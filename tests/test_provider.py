"""ClaudeProvider against the real SDK client, with HTTP answered by a mock transport."""

import json

import anthropic
import httpx2 as httpx
import pytest

from llmevals.provider import FALLBACK_BETA, ClaudeProvider, ProviderError, Request


def message(**overrides):
    body = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Paris"},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1200, "output_tokens": 300},
    }
    body.update(overrides)
    return body


def provider_answering(status: int, body: dict, sent: list[httpx.Request]) -> ClaudeProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(status, json=body)

    client = anthropic.AsyncAnthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx.MockTransport(handler)),
    )
    return ClaudeProvider(client)


async def test_request_body_and_response_parsing():
    sent: list[httpx.Request] = []
    provider = provider_answering(200, message(), sent)
    request = Request(
        model="claude-opus-5-5",
        prompt="Capital of France?",
        system="Answer in one word.",
        max_tokens=500,
        effort="low",
        output_schema={"type": "object"},
    )

    completion = await provider.complete(request)

    body = json.loads(sent[0].content)
    assert body == {
        "model": "claude-opus-5-5",
        "max_tokens": 500,
        "messages": [{"role": "user", "content": "Capital of France?"}],
        "system": "Answer in one word.",
        "output_config": {
            "effort": "low",
            "format": {"type": "json_schema", "schema": {"type": "object"}},
        },
        "fallbacks": "default",
    }
    assert FALLBACK_BETA in sent[0].headers["anthropic-beta"]
    assert completion.text == "Paris"
    assert (completion.input_tokens, completion.output_tokens) == (1200, 300)
    assert completion.cost_usd == pytest.approx(0.0108)
    assert completion.stop_reason == "end_turn" and completion.latency_ms > 0


async def test_refusal_category_is_kept():
    body = message(
        content=[],
        stop_reason="refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "no"},
    )
    completion = await provider_answering(200, body, []).complete(Request("m", "p"))
    assert completion.stop_reason == "refusal"
    assert completion.refusal_category == "cyber"


@pytest.mark.parametrize(
    ("status", "kind"),
    [(429, "rate_limited"), (529, "http_529"), (400, "http_400")],
)
async def test_api_errors_become_provider_errors(status, kind):
    error = {"type": "error", "error": {"type": "some_error", "message": "nope"}}
    with pytest.raises(ProviderError) as info:
        await provider_answering(status, error, []).complete(Request("m", "p"))
    assert info.value.kind == kind


async def test_connection_errors_become_provider_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = anthropic.AsyncAnthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProviderError) as info:
        await ClaudeProvider(client).complete(Request("m", "p"))
    assert info.value.kind == "connection"
