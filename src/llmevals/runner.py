import asyncio
from collections.abc import Callable

from llmevals.config import Case, ScorerSpec, Suite, Variant
from llmevals.provider import Provider, ProviderError, Request
from llmevals.results import CaseResult, ScoreResult, sum_costs
from llmevals.scorers import Score, Scorer, build_scorer


async def _score(scorer: Scorer, output: str, case: Case) -> Score:
    try:
        return await scorer.ascore(output, case)
    except ProviderError as exc:
        return Score(0.0, f"scorer call failed: {exc}")
    except Exception as exc:  # one buggy scorer shouldn't take the rest of the run with it
        return Score(0.0, f"scorer crashed: {type(exc).__name__}: {exc}")


async def evaluate_case(
    suite: Suite,
    variant: Variant,
    case: Case,
    scorers: list[tuple[ScorerSpec, Scorer]],
    provider: Provider,
    model: str,
    sample: int = 1,
) -> CaseResult:
    result = CaseResult(
        variant=variant.name,
        case_id=case.id,
        sample=sample,
        tags=case.tags,
        expected=case.expected,
    )
    system, prompt = variant.render(case.vars)
    request = Request(
        model=model,
        prompt=prompt,
        system=system,
        max_tokens=suite.max_tokens,
        effort=suite.effort,
        sample=sample,
    )
    try:
        completion = await provider.complete(request)
    except ProviderError as exc:
        result.error = str(exc)
        return result
    except Exception as exc:
        result.error = f"unexpected: {type(exc).__name__}: {exc}"
        return result

    result.output = completion.text
    result.model = completion.model
    result.latency_ms = completion.latency_ms
    result.input_tokens = completion.input_tokens
    result.output_tokens = completion.output_tokens
    result.cost_usd = completion.cost_usd
    result.cached = completion.cached

    if completion.stop_reason == "refusal":
        result.refusal_category = completion.refusal_category or "unspecified"
        return result
    if completion.stop_reason == "max_tokens":
        result.error = f"max_tokens: output cut off at {suite.max_tokens} tokens"
        return result

    for spec, scorer in scorers:
        score = await _score(scorer, completion.text, case)
        pass_at = spec.pass_at if spec.pass_at is not None else scorer.default_pass_at
        result.scores.append(
            ScoreResult(
                scorer=spec.label,
                value=score.value,
                passed=score.value >= pass_at,
                reason=score.reason,
            )
        )
        result.cost_usd = sum_costs([result.cost_usd, score.cost_usd])
    result.passed = all(s.passed for s in result.scores)
    return result


async def run_suite(
    suite: Suite,
    provider: Provider,
    *,
    model: str,
    variants: list[str] | None = None,
    concurrency: int = 8,
    repeat: int = 1,
    on_result: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    selected = [v for v in suite.variants if not variants or v.name in variants]
    scorers = [(spec, build_scorer(spec.type, spec.params, provider)) for spec in suite.scorers]
    # Judge calls happen inside the same slot as the generation, so `concurrency` caps the
    # total number of requests in flight, which is what rate limits care about.
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(variant: Variant, case: Case, sample: int) -> CaseResult:
        async with semaphore:
            result = await evaluate_case(suite, variant, case, scorers, provider, model, sample)
        if on_result is not None:
            on_result(result)
        return result

    samples = range(1, repeat + 1)
    return await asyncio.gather(
        *(run_one(v, c, n) for v in selected for c in suite.cases for n in samples)
    )
