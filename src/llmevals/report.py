import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader

from llmevals.results import CaseResult, Run, VariantSummary, failing_variants, summarize, tally

SUMMARY_FILE = "summary.md"
HTML_FILE = "report.html"


def fmt_pct(value: float) -> str:
    return f"{value:.1%}"


def fmt_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f}"


def fmt_cost(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def as_text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def snippet(value: Any, limit: int = 300) -> str:
    text = " ".join(as_text(value).split()).replace("`", "'")
    return text if len(text) <= limit else text[:limit] + "..."


def gate_message(summaries: list[VariantSummary], threshold: float) -> str:
    failing = failing_variants(summaries, threshold)
    if failing:
        return f"Gate: FAIL - below {threshold:.0%}: {', '.join(failing)}"
    return f"Gate: PASS - every variant at or above {threshold:.0%}"


def run_size(run: Run) -> str:
    cases = f"{len(tally(run.results))} cases"
    return f"{cases} x {run.meta.repeat} tries" if run.meta.repeat > 1 else cases


def case_label(result: CaseResult, run: Run) -> str:
    return f"{result.case_id} (try {result.sample})" if run.meta.repeat > 1 else result.case_id


def unstable_cases(run: Run) -> list[tuple[str, str]]:
    """With --repeat, the cases that both passed and failed: (variant / case, "3 of 5")."""
    return [
        (f"{variant} / {case_id}", str(tries))
        for (variant, case_id), tries in tally(run.results).items()
        if tries.unstable
    ]


def unstable_message(run: Run) -> str:
    """Empty if every case was only tried once."""
    if run.meta.repeat == 1:
        return ""
    unstable = unstable_cases(run)
    total = len(tally(run.results))
    lines = [
        f"Unstable: {len(unstable)} of {total} cases passed on some tries and failed on others"
    ]
    lines += [f"  - {name}: passed {passes}" for name, passes in unstable]
    return "\n".join(lines)


def summary_table(summaries: list[VariantSummary], scorers: list[str]) -> str:
    header = ["variant", "pass rate", *scorers, "errors", "refusals", "p50 ms", "p95 ms"]
    header += ["tokens in/out", "est. cost"]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for s in summaries:
        row = [s.variant, f"{fmt_pct(s.pass_rate)} ({s.passed}/{s.total})"]
        row += [fmt_pct(s.scorer_pass_rates[name]) for name in scorers]
        row += [str(s.errors), str(s.refusals), fmt_ms(s.latency_p50_ms), fmt_ms(s.latency_p95_ms)]
        row += [f"{s.input_tokens:,}/{s.output_tokens:,}", fmt_cost(s.cost_usd)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_markdown(run: Run) -> str:
    meta = run.meta
    summaries = summarize(run.results, meta.scorers)
    cache_hits = sum(r.cached for r in run.results)
    lines = [
        f"# {meta.suite}",
        "",
        f"Run `{meta.run_id}` | model `{meta.model}` | provider `{meta.provider}` | "
        f"effort `{meta.effort}` | {run_size(run)} in {meta.duration_s:.1f}s "
        f"({cache_hits} from cache)",
        "",
        summary_table(summaries, meta.scorers),
        "",
        gate_message(summaries, meta.threshold),
    ]
    if meta.repeat > 1:
        lines += ["", unstable_message(run)]
    failures = [r for r in run.results if not r.passed]
    if failures:
        lines += ["", f"## Failing cases ({len(failures)})"]
    for r in failures:
        lines += ["", f"### {r.variant} / {case_label(r, run)}", ""]
        lines.append(f"- expected: `{snippet(r.expected)}`")
        lines.append(f"- actual: `{snippet(r.output)}`")
        if r.error:
            lines.append(f"- error: {r.error}")
        if r.refusal_category:
            lines.append(f"- refused, category: {r.refusal_category}")
        lines += [f"- {s.scorer} ({s.value:.2f}): {s.reason}" for s in r.scores if not s.passed]
    return "\n".join(lines) + "\n"


_env = Environment(loader=PackageLoader("llmevals"), autoescape=True)
_env.filters.update(pct=fmt_pct, ms=fmt_ms, cost=fmt_cost, text=as_text)


def render_html(run: Run) -> str:
    summaries = summarize(run.results, run.meta.scorers)
    return _env.get_template("report.html.j2").render(
        meta=run.meta,
        summaries=summaries,
        gate=gate_message(summaries, run.meta.threshold),
        gate_failed=bool(failing_variants(summaries, run.meta.threshold)),
        failures=[(case_label(r, run), r) for r in run.results if not r.passed],
        size=run_size(run),
        unstable=unstable_cases(run),
    )


def write_reports(run: Run) -> tuple[Path, Path]:
    md_path = run.path / SUMMARY_FILE
    html_path = run.path / HTML_FILE
    md_path.write_text(render_markdown(run), encoding="utf-8")
    html_path.write_text(render_html(run), encoding="utf-8")
    return md_path, html_path
