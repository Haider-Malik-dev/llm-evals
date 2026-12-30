import asyncio
import json

import pytest
from conftest import make_suite

from llmevals.pricing import estimate_cost
from llmevals.provider import Completion, FakeProvider, ProviderError, Request
from llmevals.results import summarize
from llmevals.runner import run_suite
from llmevals.scorers import ExactMatch

ANSWERS = {"What is 1+1?": "2", "What is 2+2?": "4"}


def answer(request: Request) -> str:
    return ANSWERS.get(request.prompt, "?")


async def test_runs_every_variant_case_pair():
    suite = make_suite(
        variants=[
            {"name": "plain", "template": "What is {{ q }}?"},
            {"name": "terse", "template": "{{ q }} ="},
        ]
    )
    results = await run_suite(suite, FakeProvider(answer), model="claude-haiku-5-5")

    assert [(r.variant, r.case_id, r.passed) for r in results] == [
        ("plain", "two", True),
        ("plain", "four", True),
        ("terse", "two", False),
        ("terse", "four", False),
    ]
    first = results[0]
    assert first.output == "2" and first.model == "claude-haiku-5-5"
    assert first.input_tokens > 0 and first.cost_usd > 0
    assert first.scores[0].scorer == "exact_match" and first.scores[0].passed


async def test_variant_filter_and_request_params():
    suite = make_suite(
        variants=[{"name": "a", "template": "x"}, {"name": "b", "template": "y"}],
        effort="high",
        max_tokens=321,
    )
    provider = FakeProvider(answer)
    results = await run_suite(suite, provider, model="m", variants=["b"])
    assert {r.variant for r in results} == {"b"}
    assert {(c.model, c.prompt, c.effort, c.max_tokens) for c in provider.calls} == {
        ("m", "y", "high", 321)
    }


async def test_concurrency_is_capped():
    in_flight = peak = 0

    class SlowProvider(FakeProvider):
        async def complete(self, request):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return await super().complete(request)

    cases = [{"id": f"c{i}", "vars": {"q": str(i)}, "expected": "x"} for i in range(12)]
    results = await run_suite(
        make_suite(cases=cases), SlowProvider(answer), model="m", concurrency=3
    )
    assert len(results) == 12
    assert peak == 3


async def test_one_failing_call_does_not_sink_the_run():
    def flaky(request: Request) -> str:
        if "2+2" in request.prompt:
            raise ProviderError("rate_limited", "slow down")
        return answer(request)

    results = await run_suite(make_suite(), FakeProvider(flaky), model="m")
    by_id = {r.case_id: r for r in results}
    assert by_id["two"].passed
    assert not by_id["four"].passed
    assert by_id["four"].error == "rate_limited: slow down"
    assert by_id["four"].scores == []


@pytest.mark.parametrize(
    ("stop_reason", "field", "expected"),
    [
        ("refusal", "refusal_category", "bio"),
        ("max_tokens", "error", "max_tokens: output cut off at 4096 tokens"),
    ],
)
async def test_refusals_and_truncation_fail_the_case(stop_reason, field, expected):
    def respond(request: Request) -> Completion:
        return Completion("partial", request.model, stop_reason, 10, 5, refusal_category="bio")

    results = await run_suite(make_suite(), FakeProvider(respond), model="m")
    assert all(not r.passed and getattr(r, field) == expected for r in results)


async def test_crashing_scorer_is_recorded(monkeypatch):
    def boom(self, output, case):
        raise KeyError("oops")

    monkeypatch.setattr(ExactMatch, "score", boom)
    results = await run_suite(make_suite(), FakeProvider(answer), model="m")
    assert all(not r.passed for r in results)
    assert results[0].scores[0].reason == "scorer crashed: KeyError: 'oops'"


async def test_judge_cost_is_added_to_case_cost(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)

    def respond(request: Request) -> str:
        if request.output_schema:
            return json.dumps({"reasoning": "fine", "score": 5})
        return "a summary"

    suite = make_suite(scorers=[{"type": "llm_judge", "params": {"rubric": "ok?"}}])
    [result, _] = await run_suite(suite, FakeProvider(respond), model="claude-opus-5-5")

    assert result.passed and result.scores[0].value == 1.0
    generation_only = estimate_cost("claude-opus-5-5", result.input_tokens, result.output_tokens)
    assert result.cost_usd > generation_only


@pytest.mark.parametrize(
    ("model", "judge_model"),
    [("claude-unpriced", "claude-opus-5-5"), ("claude-opus-5-5", "claude-unpriced")],
)
async def test_cost_is_unknown_when_either_model_has_no_price(model, judge_model):
    # The report used to show the priced half on its own, as if it were the whole cost.
    def respond(request: Request) -> str:
        if request.output_schema:
            return json.dumps({"reasoning": "fine", "score": 5})
        return "a summary"

    judge = {"type": "llm_judge", "params": {"rubric": "ok?", "model": judge_model}}
    suite = make_suite(scorers=[judge, {"type": "contains", "params": {"values": "summary"}}])
    results = await run_suite(suite, FakeProvider(respond), model=model)

    assert [r.cost_usd for r in results] == [None, None]
    [summary] = summarize(results, ["llm_judge"])
    assert summary.cost_usd is None and summary.passed == 2


async def test_failed_calls_do_not_hide_the_cost_of_the_others():
    def flaky(request: Request) -> str:
        if "2+2" in request.prompt:
            raise ProviderError("rate_limited", "slow down")
        return answer(request)

    results = await run_suite(make_suite(), FakeProvider(flaky), model="claude-opus-5-5")
    [summary] = summarize(results, ["exact_match"])
    assert summary.cost_usd == results[0].cost_usd > 0
