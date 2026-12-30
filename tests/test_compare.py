from conftest import make_result, make_run

from llmevals.compare import baseline_gate_message, compare_runs, format_comparison


def test_compare_classifies_each_case(tmp_path):
    base = make_run(
        tmp_path / "base",
        [
            make_result("a", "regressed", True),
            make_result("a", "improved", False),
            make_result("a", "same", True),
            make_result("a", "dropped", True),
        ],
    )
    head = make_run(
        tmp_path / "head",
        [
            make_result("a", "regressed", False),
            make_result("a", "improved", True),
            make_result("a", "same", True),
            make_result("a", "added", False, error="timeout: read timed out", scores=[]),
        ],
    )

    comparison = compare_runs(base, head)

    assert [c.after.case_id for c in comparison.regressions] == ["regressed"]
    assert [c.after.case_id for c in comparison.improvements] == ["improved"]
    assert comparison.unchanged == 1
    assert comparison.only_in_base == [("a", "dropped")]
    assert comparison.only_in_head == [("a", "added")]

    text = format_comparison(comparison)
    assert "| a | 75.0% | 50.0% | -25.0 pp |" in text
    assert "Regressions (1):\n  - a / regressed: exact_match 1.00 -> 0.00 (r)" in text
    assert "Only in base: a/dropped" in text


def test_identical_runs_have_no_changes(tmp_path):
    results = [make_result("a", "x", True), make_result("b", "y", False)]
    comparison = compare_runs(make_run(tmp_path / "1", results), make_run(tmp_path / "2", results))
    assert comparison.regressions == comparison.improvements == []
    assert comparison.unchanged == 2
    assert "Regressions (0):\n  none" in format_comparison(comparison)


def test_baseline_gate_message(tmp_path):
    base = make_run(
        tmp_path / "base",
        [make_result("a", "x", True), make_result("a", "y", True), make_result("b", "z", True)],
    )
    head = make_run(tmp_path / "head", [make_result("a", "x", True), make_result("a", "y", False)])
    text = baseline_gate_message(compare_runs(base, head))
    assert text == (
        "Baseline: FAIL - 1 case(s) that passed in base now fail:\n"
        "  - a / y: exact_match 1.00 -> 0.00 (r)\n"
        "  (1 baseline case(s) not in this run)"
    )
    same = baseline_gate_message(compare_runs(head, head))
    assert same == "Baseline: PASS - no regressions against head (2 cases compared)"


def test_a_repeated_case_counts_as_passed_when_most_tries_passed(tmp_path):
    def tries(case_id, *passed):
        return [make_result("a", case_id, ok, sample=n) for n, ok in enumerate(passed, start=1)]

    base = make_run(
        tmp_path / "base",
        [*tries("steady", 1, 1, 1), *tries("shaky", 1, 0, 1), *tries("broke", 0, 1, 1)],
    )
    head = make_run(
        tmp_path / "head",
        [*tries("steady", 1, 0, 1), *tries("shaky", 0, 1, 1), *tries("broke", 1, 0, 0)],
    )
    comparison = compare_runs(base, head)
    assert comparison.unchanged == 2
    [change] = comparison.regressions
    assert change.describe() == (
        "a / broke (passed 1 of 3, was 2 of 3): exact_match 1.00 -> 0.00 (r)"
    )
    # Half is not most, and a single try against several is fine.
    single = make_run(tmp_path / "single", tries("steady", 1))
    half = make_run(tmp_path / "half", tries("steady", 1, 0))
    assert len(compare_runs(single, half).regressions) == 1
