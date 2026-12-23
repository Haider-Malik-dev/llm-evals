from conftest import make_result, make_run

from llmevals.cli import main
from llmevals.compare import compare_runs
from llmevals.github import STEP_SUMMARY_ENV, render_step_summary, write_step_summary
from llmevals.results import ScoreResult


def test_passing_run_has_table_and_gate_but_no_failures(tmp_path):
    run = make_run(tmp_path / "ok", [make_result("a", "x", True), make_result("a", "y", True)])
    text = render_step_summary(run)
    assert text.startswith("## llm-evals: demo\n\nRun `ok` | model `claude-haiku-5-5` |")
    assert "| a | 100.0% (2/2) | 100.0% |" in text
    assert "Gate: PASS - every variant at or above 50%" in text
    assert "<details>" not in text and "Baseline" not in text


def test_failing_cases_are_listed_and_escaped(tmp_path):
    nasty = ScoreResult(
        scorer="judge", value=0.25, passed=False, reason="2/5 - a | b <script>x</script>\nmore"
    )
    run = make_run(
        tmp_path / "bad",
        [
            make_result("a", "judge-fail", False, scores=[nasty]),
            make_result("a", "timed-out", False, error="timeout: read timed out", scores=[]),
            make_result("a", "declined", False, refusal_category="cyber", scores=[]),
            make_result("a", "fine", True),
        ],
    )
    text = render_step_summary(run)
    assert "Gate: FAIL - below 50%: a" in text
    assert "<summary>Failing cases (3)</summary>\n\n| variant | case | reason |" in text
    assert (
        "| a | judge-fail | judge 0.25: 2/5 - a \\| b &lt;script&gt;x&lt;/script&gt; more |" in text
    )
    assert "| a | timed-out | error: timeout: read timed out |" in text
    assert "| a | declined | refused (cyber) |" in text
    assert "<script>" not in text and "| a | fine |" not in text
    assert text.rstrip().endswith("</details>")


def test_long_failure_lists_are_capped(tmp_path):
    run = make_run(tmp_path / "many", [make_result("a", f"c{i}", False) for i in range(30)])
    text = render_step_summary(run, max_rows=5)
    assert "| a | c4 |" in text and "| a | c5 |" not in text
    assert "25 more in report.html in the run folder." in text


def test_baseline_regressions_get_their_own_table(tmp_path):
    base = make_run(tmp_path / "base", [make_result("a", "x", True), make_result("a", "y", True)])
    head = make_run(tmp_path / "head", [make_result("a", "x", False), make_result("a", "y", True)])
    text = render_step_summary(head, compare_runs(base, head))
    assert "Baseline: FAIL - 1 case(s) that passed in base now fail:\n\n| variant |" in text
    assert text.count("| a | x | exact_match 0.00: r |") == 2  # regressions, then all failures

    passing = render_step_summary(base, compare_runs(base, base))
    assert "Baseline: PASS - no regressions against base (2 cases compared)" in passing


def test_write_step_summary_appends_only_when_env_is_set(tmp_path, monkeypatch):
    run = make_run(tmp_path / "run", [make_result("a", "x", True)])
    assert write_step_summary(run) is None

    target = tmp_path / "summary.md"
    target.write_text("# Earlier step\n", encoding="utf-8")
    monkeypatch.setenv(STEP_SUMMARY_ENV, str(target))
    assert write_step_summary(run) == target
    write_step_summary(run)
    text = target.read_text(encoding="utf-8")
    assert text.startswith("# Earlier step\n## llm-evals: demo")
    assert text.count("## llm-evals: demo") == 2


SUITE = """
name: Summary Demo
variants:
  - {name: a, template: "Question {{ n }}"}
cases:
  - {id: one, vars: {n: 1}}
  - {id: two, vars: {n: 2}}
scorers:
  - {type: regex, params: {pattern: "Fake"}}
"""


def test_run_command_writes_summary_in_actions(write_yaml, tmp_path, monkeypatch, capsys):
    suite = write_yaml(SUITE)
    target = tmp_path / "step-summary.md"
    monkeypatch.setenv(STEP_SUMMARY_ENV, str(target))
    args = ["run", str(suite), "--provider", "fake", "--out", str(tmp_path / "runs")]
    assert main([*args, "--cache-path", str(tmp_path / "c.db")]) == 0
    [run_dir] = (tmp_path / "runs").iterdir()

    assert main([*args, "--no-cache", "--baseline", str(run_dir)]) == 0
    text = target.read_text(encoding="utf-8")
    assert text.count("## llm-evals: Summary Demo") == 2
    assert "Gate: PASS" in text
    assert f"Baseline: PASS - no regressions against {run_dir.name} (2 cases compared)" in text


def test_unwritable_summary_warns_without_failing_the_run(
    write_yaml, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv(STEP_SUMMARY_ENV, str(tmp_path))  # a directory cannot be opened for append
    args = ["run", str(write_yaml(SUITE)), "--provider", "fake", "--no-cache"]
    assert main([*args, "--out", str(tmp_path / "runs")]) == 0
    assert "warning: could not write the GitHub step summary" in capsys.readouterr().err
