import argparse
import asyncio
import re
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from llmevals.cache import DEFAULT_CACHE_PATH, CachedProvider, ResponseCache
from llmevals.compare import (
    Comparison,
    baseline_gate_message,
    compare_runs,
    format_comparison,
)
from llmevals.config import Suite, SuiteError, load_suite
from llmevals.github import write_step_summary
from llmevals.provider import Provider, ProviderError, make_provider
from llmevals.report import gate_message, summary_table, unstable_message, write_reports
from llmevals.results import (
    CaseResult,
    Run,
    RunFileError,
    RunMeta,
    failing_variants,
    load_run,
    save_run,
    summarize,
)
from llmevals.runner import run_suite

EXIT_OK = 0
EXIT_FAILED = 1  # a gate failed, or regressions found with --fail-on-regression
EXIT_USAGE = 2
EXIT_STOPPED = 130  # what a shell reports for a program ended by Ctrl+C


class UsageError(Exception):
    """Bad command-line input that is not about the suite file itself."""


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _names(value: str | None) -> list[str]:
    return [name.strip() for name in (value or "").split(",") if name.strip()]


def _select_cases(suite: Suite, ids: list[str], tags: list[str]) -> Suite:
    """The suite with only the cases that have one of `ids` and one of `tags`, where given."""
    known_ids = {c.id for c in suite.cases}
    known_tags = {tag for c in suite.cases for tag in c.tags}
    if unknown := sorted(set(ids) - known_ids):
        raise UsageError(f"unknown case(s): {', '.join(unknown)}")
    if unknown := sorted(set(tags) - known_tags):
        available = ", ".join(sorted(known_tags)) or "none"
        raise UsageError(f"unknown tag(s): {', '.join(unknown)} (suite has: {available})")
    cases = [
        c
        for c in suite.cases
        if (not ids or c.id in ids) and (not tags or not set(tags).isdisjoint(c.tags))
    ]
    if not cases:
        raise UsageError("no case matches both --cases and --tags")
    return suite.model_copy(update={"cases": cases})


def _new_run_dir(root: Path, suite_name: str, started: datetime) -> Path:
    """Create the run's folder. Done before the first request, because finding out that `root`
    can't be written to afterwards would throw away answers that are already paid for."""
    slug = re.sub(r"[^a-z0-9]+", "-", suite_name.lower()).strip("-") or "suite"
    base = root / f"{started:%Y%m%d-%H%M%S}-{slug}"
    path, n = base, 2
    try:
        root.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                path.mkdir()
                return path
            except FileExistsError:
                path = base.with_name(f"{base.name}-{n}")
                n += 1
    except OSError as exc:
        raise UsageError(f"cannot write runs to {root}: {exc.strerror}") from exc


def _open_cache(path: Path) -> ResponseCache:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        return ResponseCache(path)
    except (OSError, sqlite3.Error) as exc:
        raise UsageError(f"cannot use {path} as the response cache: {exc}") from exc


def _print_summary(run: Run) -> int:
    summaries = summarize(run.results, run.meta.scorers)
    print(summary_table(summaries, run.meta.scorers))
    print()
    print(gate_message(summaries, run.meta.threshold))
    if unstable := unstable_message(run):
        print(unstable)
    return EXIT_FAILED if failing_variants(summaries, run.meta.threshold) else EXIT_OK


def _load_baseline(path: Path, suite: Suite, variants: list[str]) -> Run:
    """Load and sanity-check the baseline before any paid request is made."""
    baseline = load_run(path)
    planned = {
        (v.name, c.id)
        for v in suite.variants
        if not variants or v.name in variants
        for c in suite.cases
    }
    if not planned & {r.key for r in baseline.results}:
        # A gate that compares nothing would always pass, which is worse than no gate.
        base_variants = ", ".join(baseline.meta.variants)
        raise UsageError(
            f"baseline {path} shares no (variant, case id) pairs with this run "
            f"(baseline suite: {baseline.meta.suite}, variants: {base_variants})"
        )
    if baseline.meta.suite != suite.name:
        print(
            f"warning: baseline is from suite '{baseline.meta.suite}', this run is '{suite.name}'",
            file=sys.stderr,
        )
    return baseline


def cmd_run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    variants = _names(args.variants)
    unknown = sorted(set(variants) - {v.name for v in suite.variants})
    if unknown:
        known = ", ".join(v.name for v in suite.variants)
        raise SuiteError(f"unknown variant(s): {', '.join(unknown)} (suite has: {known})")
    suite = _select_cases(suite, _names(args.cases), _names(args.tags))
    baseline = _load_baseline(args.baseline, suite, variants) if args.baseline else None

    model = suite.resolve_model(args.model)
    provider: Provider = make_provider(args.provider)
    cache = None if args.no_cache else _open_cache(args.cache_path)
    if cache is not None:
        provider = CachedProvider(provider, cache)

    total = len(variants or suite.variants) * len(suite.cases) * args.repeat
    unit = "tries" if args.repeat > 1 else "cases"
    done = 0

    def show_progress(_: CaseResult) -> None:
        nonlocal done
        done += 1
        print(f"\r{done}/{total} {unit}", end="", file=sys.stderr, flush=True)

    started = datetime.now()
    run_dir = _new_run_dir(args.out, suite.name, started)
    clock = time.perf_counter()
    try:
        results = asyncio.run(
            run_suite(
                suite,
                provider,
                model=model,
                variants=variants,
                concurrency=args.concurrency,
                repeat=args.repeat,
                on_result=show_progress,
            )
        )
    except KeyboardInterrupt:
        run_dir.rmdir()
        kept = "They were not kept (--no-cache)."
        if cache is not None:
            kept = f"They are in {args.cache_path}, so the same command goes on from there."
        print(f"\nstopped with {done} of {total} {unit} done. {kept}", file=sys.stderr)
        return EXIT_STOPPED
    except BaseException:
        run_dir.rmdir()  # nothing is in it yet
        raise
    finally:
        if cache is not None:
            cache.close()
    print(file=sys.stderr)
    if isinstance(provider, CachedProvider) and provider.not_kept:
        print(
            f"warning: {provider.not_kept} answer(s) could not be kept in {args.cache_path} "
            f"({provider.problem}), so the next run asks for them again",
            file=sys.stderr,
        )

    meta = RunMeta(
        run_id=run_dir.name,
        suite=suite.name,
        suite_path=str(args.suite),
        model=model,
        provider=args.provider,
        effort=suite.effort,
        threshold=suite.threshold,
        variants=[v.name for v in suite.variants if not variants or v.name in variants],
        scorers=[s.label for s in suite.scorers],
        started_at=started,
        duration_s=time.perf_counter() - clock,
        repeat=args.repeat,
    )
    run = save_run(run_dir, meta, results)
    _, html_path = write_reports(run)
    exit_code = _print_summary(run)
    comparison: Comparison | None = None
    if baseline is not None:
        comparison = compare_runs(baseline, run)
        print(baseline_gate_message(comparison))
        if comparison.regressions:
            exit_code = EXIT_FAILED
    try:
        write_step_summary(run, comparison)
    except OSError as exc:
        # A summary we could not write should not turn a passing gate into a failure.
        print(f"warning: could not write the GitHub step summary: {exc}", file=sys.stderr)
    print(f"\nRun saved to {run_dir}\nHTML report: {html_path}")
    return exit_code


def cmd_report(args: argparse.Namespace) -> int:
    run = load_run(args.run)
    md_path, html_path = write_reports(run)
    exit_code = _print_summary(run)
    print(f"\nWrote {md_path} and {html_path}")
    return exit_code


def cmd_compare(args: argparse.Namespace) -> int:
    comparison = compare_runs(load_run(args.base), load_run(args.head))
    print(format_comparison(comparison))
    if args.fail_on_regression and comparison.regressions:
        return EXIT_FAILED
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-evals", description="Run prompt eval suites against Claude."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a suite and write results under runs/")
    run.add_argument("suite", type=Path, help="path to a suite YAML file")
    run.add_argument("--variants", help="comma-separated variant names (default: all)")
    run.add_argument("--cases", help="comma-separated case ids to run (default: all)")
    run.add_argument("--tags", help="run only the cases that have one of these tags")
    run.add_argument("--concurrency", type=_positive_int, default=8)
    run.add_argument(
        "--repeat",
        type=_positive_int,
        default=1,
        metavar="N",
        help="ask each case N times and list the ones that don't always go the same way",
    )
    run.add_argument("--provider", choices=["claude", "fake"], default="claude")
    run.add_argument("--model", help="override the suite's model for this run")
    run.add_argument("--no-cache", action="store_true", help="always call the provider")
    run.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    run.add_argument("--out", type=Path, default=Path("runs"), help="where run folders go")
    run.add_argument(
        "--baseline",
        type=Path,
        metavar="RUN_DIR",
        help="fail if any case that passed in this earlier run now fails",
    )
    run.set_defaults(handler=cmd_run)

    report = sub.add_parser("report", help="rebuild summary.md and report.html for a run")
    report.add_argument("run", type=Path)
    report.set_defaults(handler=cmd_report)

    compare = sub.add_parser("compare", help="show per-case changes between two runs")
    compare.add_argument("base", type=Path, help="the earlier / baseline run")
    compare.add_argument("head", type=Path, help="the run to check for regressions")
    compare.add_argument("--fail-on-regression", action="store_true")
    compare.set_defaults(handler=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path.cwd() / ".env")
    # Scorer reasons can quote model output; a legacy Windows code page shouldn't crash the CLI.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (SuiteError, UsageError, RunFileError, FileNotFoundError, ProviderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
