import pytest
from conftest import make_result, make_run

from llmevals.github import render_step_summary
from llmevals.pricing import estimate_cost
from llmevals.report import render_html, render_markdown, unstable_message, write_reports
from llmevals.results import failing_variants, load_run, percentile, summarize


def test_cost_math():
    # 1M input tokens of Opus is $4, 1M output tokens is $20.
    assert estimate_cost("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)
    assert estimate_cost("claude-sonnet-5-5", 2_000, 1_000) == pytest.approx(0.014)
    assert estimate_cost("claude-haiku-5-5", 10_000, 4_000) == pytest.approx(0.003)
    assert estimate_cost("some-other-model", 10, 10) is None


def test_percentile_interpolates():
    assert percentile([40, 10, 30, 20], 50) == 25
    assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)
    assert percentile([7], 95) == 7
    assert percentile([], 50) is None


def test_summarize_per_variant():
    results = [
        make_result("a", "1", True, cost_usd=0.01, cached=True),
        make_result("a", "2", False, cost_usd=None, error="http_500: boom", scores=[]),
        make_result("a", "3", False, refusal_category="cyber", scores=[], latency_ms=300.0),
        make_result("b", "1", True, cost_usd=0.02),
    ]
    a, b = summarize(results, ["exact_match"])

    assert (a.variant, a.total, a.passed) == ("a", 3, 1)
    assert (a.errors, a.refusals, a.cache_hits) == (1, 1, 1)
    assert a.pass_rate == pytest.approx(1 / 3)
    assert a.scorer_pass_rates == {"exact_match": pytest.approx(1 / 3)}
    assert a.cost_usd == pytest.approx(0.01)
    assert a.latency_p50_ms == 100.0
    assert b.pass_rate == 1.0
    assert failing_variants([a, b], threshold=0.5) == ["a"]


def test_markdown_lists_failures_with_expected_and_actual(tmp_path):
    run = make_run(
        tmp_path / "run",
        [make_result("a", "ok", True), make_result("a", "bad", False, output="nope")],
        threshold=0.9,
    )
    text = render_markdown(run)
    assert "| a | 50.0% (1/2) | 50.0% |" in text
    assert "Gate: FAIL - below 90%: a" in text
    assert "### a / bad" in text
    assert "- expected: `yes`" in text and "- actual: `nope`" in text
    assert "### a / ok" not in text


def test_html_report_escapes_model_output(tmp_path):
    run = make_run(tmp_path / "run", [make_result("a", "x", False, output="<script>hi</script>")])
    html = render_html(run)
    assert "<script>hi" not in html
    assert "&lt;script&gt;hi" in html
    assert "Gate: FAIL" in html


def test_write_reports_and_reload(tmp_path):
    run = make_run(tmp_path / "run", [make_result("a", "x", True, expected={"k": 1})])
    md_path, html_path = write_reports(run)
    assert md_path.is_file() and html_path.is_file()

    loaded = load_run(run.path)
    assert loaded.meta == run.meta
    assert loaded.results == run.results


def test_repeated_runs_list_the_unstable_cases(tmp_path):
    results = [
        make_result("a", "steady", True, sample=1),
        make_result("a", "steady", True, sample=2),
        make_result("a", "shaky", True, sample=1),
        make_result("a", "shaky", False, sample=2),
    ]
    run = make_run(tmp_path / "run", results)
    assert unstable_message(run) == ""  # an ordinary run says nothing about it
    run.meta.repeat = 2

    assert unstable_message(run) == (
        "Unstable: 1 of 2 cases passed on some tries and failed on others\n"
        "  - a / shaky: passed 1 of 2"
    )
    markdown = render_markdown(run)
    assert "2 cases x 2 tries" in markdown
    assert "a / shaky: passed 1 of 2" in markdown
    assert "### a / shaky (try 2)" in markdown
    html = render_html(run)
    assert "Unstable cases (1)" in html
    assert "shaky (try 2)" in html
    assert "Unstable: 1 of 2 cases" in render_step_summary(run)
