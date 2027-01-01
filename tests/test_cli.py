import sqlite3

import pytest
from conftest import make_result, make_run

from llmevals.cli import main
from llmevals.provider import FakeProvider
from llmevals.results import load_run

# The fake provider answers "Fake answer <n>.", so the regex decides whether the gate passes.
SUITE = """
name: CLI Demo
threshold: 1.0
variants:
  - name: a
    template: "Question {{ n }}"
  - name: b
    template: "Q{{ n }}"
cases:
  - {id: one, vars: {n: 1}}
  - {id: two, vars: {n: 2}}
  - {id: three, vars: {n: 3}}
scorers:
  - type: regex
    params: {pattern: "PATTERN"}
"""


@pytest.fixture
def run_cli(tmp_path):
    def run(*args: str) -> int:
        return main(
            [*args, "--out", str(tmp_path / "runs"), "--cache-path", str(tmp_path / "c.db")]
        )

    return run


def test_run_writes_artifacts_and_passes_gate(write_yaml, run_cli, tmp_path, capsys):
    suite = write_yaml(SUITE.replace("PATTERN", r"^Fake answer \\d+\\.$"))
    assert run_cli("run", str(suite), "--provider", "fake") == 0

    [run_dir] = (tmp_path / "runs").iterdir()
    assert run_dir.name.endswith("-cli-demo")
    for name in ("run.json", "results.jsonl", "summary.md", "report.html"):
        assert (run_dir / name).is_file()
    assert "Gate: PASS" in capsys.readouterr().out

    run = load_run(run_dir)
    assert run.meta.provider == "fake" and run.meta.variants == ["a", "b"]
    assert len(run.results) == 6 and not any(r.cached for r in run.results)


def test_second_run_is_served_from_cache(write_yaml, run_cli, tmp_path):
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    assert run_cli("run", str(suite), "--provider", "fake", "--variants", "b") == 0
    assert run_cli("run", str(suite), "--provider", "fake", "--variants", "b") == 0
    second = sorted((tmp_path / "runs").iterdir())[-1]
    assert all(r.cached for r in load_run(second).results)


def test_gate_failure_exits_1(write_yaml, run_cli, capsys):
    suite = write_yaml(SUITE.replace("PATTERN", "^never$"))
    assert run_cli("run", str(suite), "--provider", "fake", "--no-cache") == 1
    assert "Gate: FAIL - below 100%: a, b" in capsys.readouterr().out


def test_failing_case_with_a_date_in_expected_is_reported(write_yaml, run_cli, tmp_path):
    # Used to crash while writing the reports: a date object is not JSON serialisable.
    text = SUITE.replace("vars: {n: 1}", "vars: {n: 1}, expected: {d: 2026-03-04}")
    suite = write_yaml(text.replace("PATTERN", "^never$"))
    assert run_cli("run", str(suite), "--provider", "fake", "--no-cache") == 1
    [run_dir] = (tmp_path / "runs").iterdir()
    assert '{"d": "2026-03-04"}' in (run_dir / "summary.md").read_text(encoding="utf-8")


def test_unknown_variant_exits_2(write_yaml, run_cli, capsys):
    suite = write_yaml(SUITE.replace("PATTERN", "x"))
    assert run_cli("run", str(suite), "--provider", "fake", "--variants", "a,zzz") == 2
    assert "unknown variant(s): zzz (suite has: a, b)" in capsys.readouterr().err


def test_invalid_suite_exits_2(write_yaml, run_cli, capsys):
    suite = write_yaml("name: broken\nvariants: []\n")
    assert run_cli("run", str(suite), "--provider", "fake") == 2
    err = capsys.readouterr().err
    assert "invalid suite" in err
    assert "variants: List should have at least 1 item" in err
    assert "cases: Field required" in err


def test_report_rebuilds_files_and_applies_gate(tmp_path):
    run = make_run(tmp_path / "r", [make_result("a", "x", False)], threshold=0.5)
    assert main(["report", str(run.path)]) == 1
    assert (run.path / "report.html").is_file()
    assert main(["report", str(tmp_path / "nope")]) == 2


def test_compare_exit_code(tmp_path, capsys):
    base = make_run(tmp_path / "base", [make_result("a", "x", True)])
    head = make_run(tmp_path / "head", [make_result("a", "x", False)])
    assert main(["compare", str(base.path), str(head.path)]) == 0
    assert main(["compare", str(base.path), str(head.path), "--fail-on-regression"]) == 1
    assert main(["compare", str(base.path), str(base.path), "--fail-on-regression"]) == 0
    assert "Regressions (1)" in capsys.readouterr().out


def baseline_run(tmp_path, passed: bool, variants=("a", "b")):
    cases = ("one", "two", "three")
    results = [make_result(v, c, passed) for v in variants for c in cases]
    return make_run(tmp_path / "baseline", results)


def test_baseline_gate_passes_when_nothing_regressed(write_yaml, run_cli, tmp_path, capsys):
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    assert run_cli("run", str(suite), "--provider", "fake") == 0
    [first] = (tmp_path / "runs").iterdir()
    capsys.readouterr()

    assert run_cli("run", str(suite), "--provider", "fake", "--baseline", str(first)) == 0
    out = capsys.readouterr().out
    assert f"Baseline: PASS - no regressions against {first.name} (6 cases compared)" in out


def test_baseline_gate_fails_on_regression_even_above_threshold(
    write_yaml, run_cli, tmp_path, capsys
):
    base = baseline_run(tmp_path, passed=True)
    suite = write_yaml(SUITE.replace("threshold: 1.0", "threshold: 0").replace("PATTERN", "^no$"))
    assert run_cli("run", str(suite), "--provider", "fake", "--baseline", str(base.path)) == 1
    captured = capsys.readouterr()
    assert "Gate: PASS" in captured.out
    assert "Baseline: FAIL - 6 case(s) that passed in baseline now fail:" in captured.out
    assert "  - a / one: pass/fail changed" in captured.out
    assert "warning: baseline is from suite 'demo', this run is 'CLI Demo'" in captured.err


def test_baseline_gate_ignores_improvements(write_yaml, run_cli, tmp_path, capsys):
    base = baseline_run(tmp_path, passed=False)
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    assert run_cli("run", str(suite), "--provider", "fake", "--baseline", str(base.path)) == 0
    assert "Baseline: PASS" in capsys.readouterr().out


def test_baseline_gate_only_checks_selected_variants(write_yaml, run_cli, tmp_path, capsys):
    base = baseline_run(tmp_path, passed=True)
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    args = ("run", str(suite), "--provider", "fake", "--variants", "a")
    assert run_cli(*args, "--baseline", str(base.path)) == 0
    out = capsys.readouterr().out
    assert "no regressions against baseline (3 cases compared)" in out
    assert "(3 baseline case(s) not in this run)" in out


def test_bad_baseline_fails_before_any_request(write_yaml, run_cli, tmp_path, capsys):
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    assert run_cli("run", str(suite), "--provider", "fake", "--baseline", str(tmp_path)) == 2
    assert "does not look like a run directory" in capsys.readouterr().err

    other = baseline_run(tmp_path, passed=True, variants=("zzz",))
    assert run_cli("run", str(suite), "--provider", "fake", "--baseline", str(other.path)) == 2
    err = capsys.readouterr().err
    assert "shares no (variant, case id) pairs with this run" in err
    assert "variants: zzz" in err
    assert not (tmp_path / "runs").exists()


def test_cache_path_in_a_new_folder_is_created(write_yaml, tmp_path):
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    cache_path = tmp_path / "new" / "folder" / "cache.db"
    args = ["run", str(suite), "--provider", "fake", "--out", str(tmp_path / "runs")]
    assert main([*args, "--cache-path", str(cache_path)]) == 0
    assert cache_path.is_file()


def test_answers_that_could_not_be_cached_are_counted(
    write_yaml, run_cli, tmp_path, monkeypatch, capsys
):
    def full(self, key, completion):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr("llmevals.cache.ResponseCache.put", full)
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    assert run_cli("run", str(suite), "--provider", "fake") == 0
    err = capsys.readouterr().err
    assert "6 answer(s) could not be kept in" in err and "database or disk is full" in err


def test_cache_path_that_is_not_a_cache_exits_2(write_yaml, tmp_path, capsys):
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    args = ["run", str(suite), "--provider", "fake", "--out", str(tmp_path / "runs")]
    for path in (tmp_path, suite):  # a folder, and a file that is not a database
        assert main([*args, "--cache-path", str(path)]) == 2
        assert f"error: cannot use {path} as the response cache" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


TAGGED = SUITE.replace("id: one,", "id: one, tags: [easy],").replace(
    "id: two,", "id: two, tags: [hard, long],"
)


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--cases", "three,one"], ["one", "three"]),
        (["--tags", "hard,easy"], ["one", "two"]),
        (["--tags", "long", "--cases", "one,two"], ["two"]),
    ],
)
def test_run_only_some_cases(write_yaml, run_cli, tmp_path, flags, expected):
    suite = write_yaml(TAGGED.replace("PATTERN", "Fake"))
    assert run_cli("run", str(suite), "--provider", "fake", "--variants", "a", *flags) == 0
    [run_dir] = (tmp_path / "runs").iterdir()
    assert [r.case_id for r in load_run(run_dir).results] == expected


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--cases", "one,nope"], "unknown case(s): nope"),
        (["--tags", "nope"], "unknown tag(s): nope (suite has: easy, hard, long)"),
        (["--tags", "easy", "--cases", "two"], "no case matches both --cases and --tags"),
    ],
)
def test_a_selection_that_makes_no_sense_exits_2(write_yaml, run_cli, capsys, flags, message):
    suite = write_yaml(TAGGED.replace("PATTERN", "Fake"))
    assert run_cli("run", str(suite), "--provider", "fake", *flags) == 2
    assert message in capsys.readouterr().err


def test_baseline_gate_compares_only_the_selected_cases(write_yaml, run_cli, tmp_path, capsys):
    base = baseline_run(tmp_path, passed=True)
    suite = write_yaml(TAGGED.replace("PATTERN", "Fake"))
    args = ("run", str(suite), "--provider", "fake", "--cases", "one")
    assert run_cli(*args, "--baseline", str(base.path)) == 0
    assert "no regressions against baseline (2 cases compared)" in capsys.readouterr().out


def test_an_unusable_out_folder_is_found_before_any_request(
    write_yaml, tmp_path, capsys, monkeypatch
):
    # The folder used to be made after the run, so this ended in a traceback once every answer
    # was paid for.
    provider = FakeProvider()
    monkeypatch.setattr("llmevals.cli.make_provider", lambda name: provider)
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    taken = tmp_path / "runs"
    taken.write_text("a file, not a folder")
    assert main(["run", str(suite), "--no-cache", "--out", str(taken)]) == 2
    assert f"error: cannot write runs to {taken}" in capsys.readouterr().err
    assert provider.calls == []


def test_no_empty_run_folder_is_left_when_a_run_is_stopped(write_yaml, tmp_path, monkeypatch):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("llmevals.cli.run_suite", stop)
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    args = ["run", str(suite), "--provider", "fake", "--no-cache", "--out", f"{tmp_path}/runs"]
    assert main(args) == 130
    assert list((tmp_path / "runs").iterdir()) == []


def test_a_stopped_run_goes_on_from_the_cache(write_yaml, run_cli, tmp_path, monkeypatch, capsys):
    def stop_at_the_third(request):
        if len(provider.calls) == 3:
            raise KeyboardInterrupt
        return "Fake answer 1."

    provider = FakeProvider(stop_at_the_third)
    monkeypatch.setattr("llmevals.cli.make_provider", lambda name: provider)
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    assert run_cli("run", str(suite), "--concurrency", "1") == 130
    err = capsys.readouterr().err
    assert "stopped with 2 of 6 cases done. They are in" in err and "Traceback" not in err

    assert run_cli("run", str(suite), "--concurrency", "1") == 0
    [run_dir] = (tmp_path / "runs").iterdir()
    assert sum(r.cached for r in load_run(run_dir).results) == 2


def test_damaged_files_exit_2_and_are_named(write_yaml, run_cli, tmp_path, capsys):
    # Exit code 1 means a failed gate, which is what a traceback looks like to CI.
    suite = write_yaml(SUITE.replace("PATTERN", "Fake"))
    base = make_run(tmp_path / "base", [make_result("a", "one", True)])
    results = base.path / "results.jsonl"
    results.write_bytes(results.read_bytes() + b'{"variant": "a", "case_')
    args = ("run", str(suite), "--provider", "fake", "--baseline", str(base.path))
    assert run_cli(*args) == 2
    assert f"error: {results}, line 2 is damaged" in capsys.readouterr().err

    (base.path / "run.json").write_text("{}")
    assert main(["compare", str(base.path), str(base.path)]) == 2
    assert "run.json is damaged: run_id: Field required" in capsys.readouterr().err

    suite.write_text(suite.read_text(), encoding="utf-16")  # what PowerShell's > writes
    assert run_cli("run", str(suite), "--provider", "fake") == 2
    assert "is not UTF-8 text" in capsys.readouterr().err


def test_repeat_is_saved_with_the_run(write_yaml, run_cli, tmp_path, capsys):
    suite = write_yaml(SUITE.replace("PATTERN", "[02468][.]$").replace("1.0", "0.0"))
    assert run_cli("run", str(suite), "--provider", "fake", "--repeat", "4") == 0
    printed = capsys.readouterr()
    assert "24/24 tries" in printed.err
    assert "Unstable: " in printed.out

    [run_dir] = (tmp_path / "runs").iterdir()
    run = load_run(run_dir)
    assert run.meta.repeat == 4
    assert [r.sample for r in run.results[:5]] == [1, 2, 3, 4, 1]
    with pytest.raises(SystemExit):
        run_cli("run", str(suite), "--provider", "fake", "--repeat", "0")
