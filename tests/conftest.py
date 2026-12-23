import textwrap
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from llmevals.config import Case, Suite
from llmevals.results import CaseResult, Run, RunMeta, ScoreResult, save_run


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tests must never reach the real API, even on a machine with credentials configured, and
    # must not write into the real job summary when the suite itself runs in GitHub Actions.
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "LLM_MODEL",
        "GITHUB_STEP_SUMMARY",
    ):
        monkeypatch.delenv(name, raising=False)


def make_suite(**overrides: Any) -> Suite:
    data: dict[str, Any] = {
        "name": "unit",
        "variants": [{"name": "plain", "template": "What is {{ q }}?"}],
        "cases": [
            {"id": "two", "vars": {"q": "1+1"}, "expected": "2"},
            {"id": "four", "vars": {"q": "2+2"}, "expected": "4"},
        ],
        "scorers": [{"type": "exact_match"}],
    }
    data.update(overrides)
    return Suite.model_validate(data)


def case(expected: Any = None, **variables: Any) -> Case:
    return Case(id="c", vars=variables, expected=expected)


def make_result(variant: str, case_id: str, passed: bool, **fields: Any) -> CaseResult:
    fields.setdefault("latency_ms", 100.0)
    fields.setdefault("output", "yes" if passed else "no")
    fields.setdefault("expected", "yes")
    score = ScoreResult(scorer="exact_match", value=float(passed), passed=passed, reason="r")
    fields.setdefault("scores", [score])
    return CaseResult(variant=variant, case_id=case_id, passed=passed, **fields)


def make_run(path: Path, results: list[CaseResult], threshold: float = 0.5) -> Run:
    meta = RunMeta(
        run_id=path.name,
        suite="demo",
        suite_path="demo.yaml",
        model="claude-haiku-5-5",
        provider="fake",
        effort="low",
        threshold=threshold,
        variants=sorted({r.variant for r in results}),
        scorers=["exact_match"],
        started_at=datetime(2026, 1, 2, 3, 4, 5),
        duration_s=1.5,
    )
    return save_run(path, meta, results)


@pytest.fixture
def write_yaml(tmp_path: Path) -> Callable[[str], Path]:
    def write(text: str, name: str = "suite.yaml") -> Path:
        path = tmp_path / name
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    return write
