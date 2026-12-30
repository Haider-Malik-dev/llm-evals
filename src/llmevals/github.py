"""Markdown for the GitHub Actions job summary page.

GitHub sets GITHUB_STEP_SUMMARY to a file path in every step; Markdown appended to that file is
shown on the workflow run's summary page. Outside Actions the variable is unset and nothing is
written.
"""

import os
from pathlib import Path

from llmevals.compare import Comparison, baseline_verdict
from llmevals.report import (
    case_label,
    gate_message,
    run_size,
    snippet,
    summary_table,
    unstable_message,
)
from llmevals.results import CaseResult, Run, summarize

STEP_SUMMARY_ENV = "GITHUB_STEP_SUMMARY"
MAX_ROWS = 25  # GitHub caps a step summary at 1 MiB; the full detail is in report.html


def _cell(value: object, limit: int = 160) -> str:
    # Table cells hold model output and judge reasons: keep them on one line, escape pipes and
    # stop raw HTML from rendering.
    text = snippet(value, limit).replace("\\", "\\\\").replace("|", "\\|")
    return text.replace("<", "&lt;").replace(">", "&gt;")


def failure_reason(result: CaseResult) -> str:
    if result.error:
        return f"error: {result.error}"
    if result.refusal_category:
        return f"refused ({result.refusal_category})"
    failed = [f"{s.scorer} {s.value:.2f}: {s.reason}" for s in result.scores if not s.passed]
    return "; ".join(failed) or "failed"


def _case_table(results: list[CaseResult], run: Run, max_rows: int) -> list[str]:
    lines = ["| variant | case | reason |", "| --- | --- | --- |"]
    for r in results[:max_rows]:
        case = _cell(case_label(r, run))
        lines.append(f"| {_cell(r.variant)} | {case} | {_cell(failure_reason(r))} |")
    if len(results) > max_rows:
        lines += ["", f"{len(results) - max_rows} more in report.html in the run folder."]
    return lines


def render_step_summary(
    run: Run, comparison: Comparison | None = None, max_rows: int = MAX_ROWS
) -> str:
    meta = run.meta
    summaries = summarize(run.results, meta.scorers)
    cache_hits = sum(r.cached for r in run.results)
    lines = [
        f"## llm-evals: {meta.suite}",
        "",
        f"Run `{meta.run_id}` | model `{meta.model}` | provider `{meta.provider}` | "
        f"{run_size(run)} in {meta.duration_s:.1f}s ({cache_hits} from cache)",
        "",
        summary_table(summaries, meta.scorers),
        "",
        gate_message(summaries, meta.threshold),
    ]
    if meta.repeat > 1:
        lines += ["", unstable_message(run).splitlines()[0]]
    if comparison is not None:
        lines += ["", baseline_verdict(comparison)]
        if comparison.regressions:
            lines += ["", *_case_table([c.after for c in comparison.regressions], run, max_rows)]

    failures = [r for r in run.results if not r.passed]
    if failures:
        # The blank lines around the table are needed for GitHub to render it inside <details>.
        lines += ["", "<details>", f"<summary>Failing cases ({len(failures)})</summary>", ""]
        lines += [*_case_table(failures, run, max_rows), "", "</details>"]
    return "\n".join(lines) + "\n"


def write_step_summary(run: Run, comparison: Comparison | None = None) -> Path | None:
    """Append the run summary to $GITHUB_STEP_SUMMARY if it is set. Returns the path written."""
    target = os.environ.get(STEP_SUMMARY_ENV)
    if not target:
        return None
    path = Path(target)
    # Append: other steps' commands may already have written to the same file.
    with path.open("a", encoding="utf-8") as fh:
        fh.write(render_step_summary(run, comparison) + "\n")
    return path
