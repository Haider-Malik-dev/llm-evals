from dataclasses import dataclass, field

from llmevals.report import fmt_pct
from llmevals.results import CaseResult, CaseTally, Run, summarize, tally


@dataclass
class Change:
    old: CaseTally
    new: CaseTally

    @property
    def before(self) -> CaseResult:
        return self.old.typical

    @property
    def after(self) -> CaseResult:
        return self.new.typical

    def describe(self) -> str:
        label = f"{self.after.variant} / {self.after.case_id}"
        if len(self.old.tries) > 1 or len(self.new.tries) > 1:
            label += f" (passed {self.new}, was {self.old})"
        if self.after.error:
            return f"{label}: {self.after.error}"
        if self.after.refusal_category:
            return f"{label}: refused ({self.after.refusal_category})"
        before = {s.scorer: s for s in self.before.scores}
        flips = []
        for score in self.after.scores:
            old = before.get(score.scorer)
            if old is not None and old.passed != score.passed:
                change = f"{old.value:.2f} -> {score.value:.2f}"
                flips.append(f"{score.scorer} {change} ({score.reason})")
        return f"{label}: " + ("; ".join(flips) or "pass/fail changed")


@dataclass
class Comparison:
    base: Run
    head: Run
    regressions: list[Change] = field(default_factory=list)
    improvements: list[Change] = field(default_factory=list)
    unchanged: int = 0
    only_in_base: list[tuple[str, str]] = field(default_factory=list)
    only_in_head: list[tuple[str, str]] = field(default_factory=list)


def compare_runs(base: Run, head: Run) -> Comparison:
    """Match cases by (variant, case id) and report the ones whose pass/fail flipped. A case
    that was tried more than once passes if more than half of its tries did."""
    comparison = Comparison(base, head)
    before = tally(base.results)
    after = tally(head.results)
    for key, new in after.items():
        old = before.get(key)
        if old is None:
            comparison.only_in_head.append(key)
        elif old.passed and not new.passed:
            comparison.regressions.append(Change(old, new))
        elif new.passed and not old.passed:
            comparison.improvements.append(Change(old, new))
        else:
            comparison.unchanged += 1
    comparison.only_in_base = [key for key in before if key not in after]
    return comparison


def baseline_verdict(comparison: Comparison) -> str:
    """One-line PASS/FAIL for `run --baseline`."""
    base_id = comparison.base.meta.run_id
    if comparison.regressions:
        count = len(comparison.regressions)
        return f"Baseline: FAIL - {count} case(s) that passed in {base_id} now fail:"
    compared = len(comparison.improvements) + comparison.unchanged
    return f"Baseline: PASS - no regressions against {base_id} ({compared} cases compared)"


def baseline_gate_message(comparison: Comparison) -> str:
    """The verdict, followed by the regressions if there are any."""
    lines = [baseline_verdict(comparison)]
    lines += [f"  - {change.describe()}" for change in comparison.regressions]
    if comparison.only_in_base:
        lines.append(f"  ({len(comparison.only_in_base)} baseline case(s) not in this run)")
    return "\n".join(lines)


def format_comparison(comparison: Comparison) -> str:
    base, head = comparison.base.meta, comparison.head.meta
    lines = [
        f"Comparing {base.run_id} ({base.model}) -> {head.run_id} ({head.model})",
        "",
        "| variant | base | head | change |",
        "| --- | --- | --- | --- |",
    ]
    base_rates = {s.variant: s.pass_rate for s in summarize(comparison.base.results, base.scorers)}
    for s in summarize(comparison.head.results, head.scorers):
        old = base_rates.get(s.variant)
        if old is None:
            lines.append(f"| {s.variant} | - | {fmt_pct(s.pass_rate)} | new |")
        else:
            delta = f"{(s.pass_rate - old) * 100:+.1f} pp"
            lines.append(f"| {s.variant} | {fmt_pct(old)} | {fmt_pct(s.pass_rate)} | {delta} |")

    for title, changes in (
        ("Regressions", comparison.regressions),
        ("Improvements", comparison.improvements),
    ):
        lines += ["", f"{title} ({len(changes)}):"]
        lines += [f"  - {change.describe()}" for change in changes] or ["  none"]

    lines += ["", f"Unchanged: {comparison.unchanged}"]
    if comparison.only_in_base:
        lines.append(f"Only in base: {', '.join('/'.join(k) for k in comparison.only_in_base)}")
    if comparison.only_in_head:
        lines.append(f"Only in head: {', '.join('/'.join(k) for k in comparison.only_in_head)}")
    return "\n".join(lines)
