import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

RESULTS_FILE = "results.jsonl"
META_FILE = "run.json"


class RunFileError(Exception):
    """A file of an earlier run could not be read. The message names the file."""


class ScoreResult(BaseModel):
    scorer: str
    value: float
    passed: bool
    reason: str = ""


class CaseResult(BaseModel):
    variant: str
    case_id: str
    sample: int = 1  # which try of `--repeat` this is
    tags: list[str] = Field(default_factory=list)
    expected: Any = None
    output: str = ""
    passed: bool = False
    error: str | None = None
    refusal_category: str | None = None
    scores: list[ScoreResult] = Field(default_factory=list)
    model: str | None = None
    latency_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    cached: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return self.variant, self.case_id


class RunMeta(BaseModel):
    run_id: str
    suite: str
    suite_path: str
    model: str
    provider: str
    effort: str
    threshold: float
    variants: list[str]
    scorers: list[str]
    started_at: datetime
    duration_s: float
    repeat: int = 1


@dataclass
class Run:
    path: Path
    meta: RunMeta
    results: list[CaseResult]


@dataclass
class CaseTally:
    """All tries of one case with one variant."""

    tries: list[CaseResult]

    @property
    def passes(self) -> int:
        return sum(r.passed for r in self.tries)

    @property
    def passed(self) -> bool:
        return self.passes * 2 > len(self.tries)

    @property
    def unstable(self) -> bool:
        return 0 < self.passes < len(self.tries)

    @property
    def typical(self) -> CaseResult:
        """The first try that went the way most of them did."""
        return next(r for r in self.tries if r.passed == self.passed)

    def __str__(self) -> str:
        return f"{self.passes} of {len(self.tries)}"


def tally(results: list[CaseResult]) -> dict[tuple[str, str], CaseTally]:
    cases: dict[tuple[str, str], CaseTally] = {}
    for result in results:
        cases.setdefault(result.key, CaseTally([])).tries.append(result)
    return cases


def save_run(path: Path, meta: RunMeta, results: list[CaseResult]) -> Run:
    path.mkdir(parents=True, exist_ok=True)
    (path / META_FILE).write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    with (path / RESULTS_FILE).open("w", encoding="utf-8") as fh:
        for result in results:
            fh.write(result.model_dump_json() + "\n")
    return Run(path, meta, results)


def load_run(path: str | Path) -> Run:
    path = Path(path)
    if not (path / RESULTS_FILE).is_file() or not (path / META_FILE).is_file():
        raise FileNotFoundError(f"{path} does not look like a run directory")
    reading = str(path / META_FILE)
    try:
        meta = RunMeta.model_validate_json((path / META_FILE).read_bytes())
        results = []
        with (path / RESULTS_FILE).open("rb") as fh:
            for number, line in enumerate(fh, start=1):
                reading = f"{path / RESULTS_FILE}, line {number}"
                if line.strip():
                    results.append(CaseResult.model_validate_json(line))
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error["loc"])
        problem = f"{where}: {error['msg']}" if where else error["msg"]
        raise RunFileError(f"{reading} is damaged: {problem}") from exc
    except OSError as exc:
        raise RunFileError(f"cannot read {reading}: {exc.strerror}") from exc
    return Run(path, meta, results)


def percentile(values: list[float], pct: float) -> float | None:
    """Linear interpolation between closest ranks, same as numpy's default."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def sum_costs(costs: list[float | None]) -> float | None:
    """The total, or None if any part is unknown: a partial sum would look like the whole."""
    known = [c for c in costs if c is not None]
    return sum(known) if known and len(known) == len(costs) else None


@dataclass
class VariantSummary:
    variant: str
    total: int
    passed: int
    errors: int
    refusals: int
    cache_hits: int
    scorer_pass_rates: dict[str, float]
    cost_usd: float | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    input_tokens: int
    output_tokens: int

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0


def summarize(results: list[CaseResult], scorers: list[str]) -> list[VariantSummary]:
    by_variant: dict[str, list[CaseResult]] = {}
    for result in results:
        by_variant.setdefault(result.variant, []).append(result)

    summaries = []
    for variant, rows in by_variant.items():
        # Errored and refused cases count as failures for every scorer, not as missing data.
        scorer_passes = dict.fromkeys(scorers, 0)
        for row in rows:
            for score in row.scores:
                if score.passed and score.scorer in scorer_passes:
                    scorer_passes[score.scorer] += 1
        # A call that failed has no cost and no tokens. Tokens without a cost mean the model has
        # no known price.
        costs = [r.cost_usd for r in rows if r.cost_usd is not None or r.input_tokens]
        latencies = [r.latency_ms for r in rows if r.latency_ms is not None]
        summaries.append(
            VariantSummary(
                variant=variant,
                total=len(rows),
                passed=sum(r.passed for r in rows),
                errors=sum(r.error is not None for r in rows),
                refusals=sum(r.refusal_category is not None for r in rows),
                cache_hits=sum(r.cached for r in rows),
                scorer_pass_rates={s: n / len(rows) for s, n in scorer_passes.items()},
                cost_usd=sum_costs(costs),
                latency_p50_ms=percentile(latencies, 50),
                latency_p95_ms=percentile(latencies, 95),
                input_tokens=sum(r.input_tokens for r in rows),
                output_tokens=sum(r.output_tokens for r in rows),
            )
        )
    return summaries


def failing_variants(summaries: list[VariantSummary], threshold: float) -> list[str]:
    return [s.variant for s in summaries if s.pass_rate < threshold]
