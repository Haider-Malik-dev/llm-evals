import pytest
from conftest import make_result, make_run

from llmevals.cli import main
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
