from pathlib import Path

import pytest
from conftest import make_suite

from llmevals.config import SuiteError, Variant, load_suite
from llmevals.scorers import build_scorer

SUITES_DIR = Path(__file__).parent.parent / "suites"

VALID = """
name: demo
effort: low
variants:
  - name: v1
    system: You answer in {{ language }}.
    template: "Translate: {{ text }}"
cases:
  - id: hello
    vars: {language: French, text: hello}
    expected: bonjour
scorers:
  - type: exact_match
"""


@pytest.mark.parametrize("path", sorted(SUITES_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_example_suites_load(path):
    suite = load_suite(path)
    assert 10 <= len(suite.cases) <= 20
    assert len(suite.variants) >= 2


def test_valid_suite_defaults_and_rendering(write_yaml):
    suite = load_suite(write_yaml(VALID))
    assert (suite.max_tokens, suite.threshold, suite.effort) == (4096, 0.8, "low")
    assert suite.variants[0].render(suite.cases[0].vars) == (
        "You answer in French.",
        "Translate: hello",
    )


def test_model_resolution_order(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert make_suite().resolve_model() == "claude-opus-5-5"
    monkeypatch.setenv("LLM_MODEL", "claude-haiku-5-5")
    assert make_suite().resolve_model() == "claude-haiku-5-5"
    assert make_suite(model="claude-sonnet-5-5").resolve_model() == "claude-sonnet-5-5"
    assert make_suite(model="claude-sonnet-5-5").resolve_model("x") == "x"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("temperature: 0.2\n", "temperature cannot be set"),
        ("top_k: 5\n", "top_k cannot be set"),
        ("effort: extreme\n", "effort: Input should be"),
        ("threshold: 1.5\n", "threshold: Input should be less than or equal to 1"),
        ("retries: 3\n", "retries: Extra inputs are not permitted"),
    ],
)
def test_invalid_top_level_fields(write_yaml, change, message):
    with pytest.raises(SuiteError, match=message):
        load_suite(write_yaml(VALID.replace("effort: low\n", change)))


def test_undefined_template_variable_names_variant_and_case(write_yaml):
    with pytest.raises(SuiteError, match="variant 'v1', case 'hello': 'text2' is undefined"):
        load_suite(write_yaml(VALID.replace("{{ text }}", "{{ text2 }}")))


def test_template_syntax_error(write_yaml):
    with pytest.raises(SuiteError, match="template syntax error"):
        load_suite(write_yaml(VALID.replace("{{ text }}", "{{ text ")))


def test_duplicate_case_ids():
    cases = [{"id": "a", "expected": "1"}, {"id": "a", "expected": "2"}]
    with pytest.raises(ValueError, match="duplicate case id"):
        make_suite(cases=cases, variants=[{"name": "v", "template": "x"}])


def test_scorer_problems_are_load_errors(write_yaml):
    with pytest.raises(SuiteError, match="unknown scorer 'fuzzy'"):
        load_suite(write_yaml(VALID.replace("type: exact_match", "type: fuzzy")))
    with pytest.raises(SuiteError, match="needs 'expected' on every case; missing on: hello"):
        load_suite(write_yaml(VALID.replace("    expected: bonjour\n", "")))


@pytest.mark.parametrize(
    ("scorer", "message"),
    [
        ({"type": "llm_judge", "params": {"rubric": "ok?", "effort": "extreme"}}, "effort: "),
        ({"type": "llm_judge", "params": {"rubric": "ok?", "max_tokens": -5}}, "max_tokens: "),
        ({"type": "llm_judge", "params": {"rubric": None}}, "rubric: "),
        ({"type": "llm_judge", "params": {"rubric": "ok?", "provider": "x"}}, "provider"),
        ({"type": "json_fields", "params": {"fields": "priority"}}, "fields: "),
        ({"type": "regex", "params": {"pattern": "x", "ignore_case": "maybe"}}, "ignore_case: "),
        ({"type": "not_contains", "params": {"values": None}}, "values: "),
    ],
)
def test_wrong_scorer_params_are_load_errors(scorer, message):
    # These used to load, and then failed every case after its request had been paid for.
    with pytest.raises(ValueError, match=f"bad params for scorer '{scorer['type']}': .*{message}"):
        make_suite(scorers=[scorer])


def test_scorer_params_accept_the_documented_forms():
    make_suite(
        scorers=[
            {"type": "contains", "params": {"values": [42, 1.5, True, "x"]}},
            {"type": "not_contains", "params": {"values": 42}},
            {"type": "numeric", "params": {"tolerance": 1}},
            {"type": "regex", "params": {"pattern": "(x)", "group": 1}},
        ]
    )


@pytest.mark.parametrize(
    ("scorer", "expected", "message"),
    [
        ("json_fields", "billing", "has to be a mapping"),
        ("json_fields", {}, "every JSON object would pass"),
        ("contains", [], "every reply would pass"),
        ("contains", "", "every reply would pass"),
        ("numeric", "about twelve", "has to be a number, got 'about twelve'"),
        ("numeric", True, "has to be a number, got True"),
    ],
)
def test_expected_a_scorer_cannot_use_is_a_load_error(scorer, expected, message):
    cases = [{"id": "a", "vars": {"q": "1"}, "expected": expected}]
    with pytest.raises(ValueError, match=f"scorer '{scorer}', case 'a': .*{message}"):
        make_suite(cases=cases, scorers=[{"type": scorer}])


@pytest.mark.parametrize("values", [[], "", ["Paris", ""]])
@pytest.mark.parametrize("scorer", ["contains", "not_contains"])
def test_looking_for_nothing_is_a_load_error(scorer, values):
    with pytest.raises(ValueError, match=f"{scorer}: 'values' is empty or has an empty text in it"):
        make_suite(scorers=[{"type": scorer, "params": {"values": values}}])


def test_a_field_that_expected_does_not_have_is_a_load_error():
    scorer = {"type": "json_fields", "params": {"fields": ["team", "prioritty"]}}
    cases = [{"id": "a", "vars": {"q": "1"}, "expected": {"team": "billing", "priority": "high"}}]
    with pytest.raises(ValueError, match="'fields' has prioritty, 'expected' has not"):
        make_suite(cases=cases, scorers=[scorer])


def test_unreadable_or_malformed_files(write_yaml, tmp_path):
    with pytest.raises(SuiteError, match="cannot read"):
        load_suite(tmp_path / "missing.yaml")
    with pytest.raises(SuiteError, match="invalid YAML"):
        load_suite(write_yaml("name: [unclosed"))
    with pytest.raises(SuiteError, match="mapping at the top level"):
        load_suite(write_yaml("- just\n- a list\n"))


def test_unquoted_dates_stay_as_written(write_yaml):
    # YAML reads 2026-03-04 as a date object, which never equals the text a model returns.
    suite = load_suite(
        write_yaml(
            VALID.replace("text: hello", "text: 2026-03-04").replace(
                "expected: bonjour", "expected: {due: 2026-03-04, at: 2026-03-04T10:00:00Z}"
            )
        )
    )
    [case] = suite.cases
    assert case.expected == {"due": "2026-03-04", "at": "2026-03-04T10:00:00Z"}
    assert suite.variants[0].render(case.vars)[1] == "Translate: 2026-03-04"


def test_unquoted_yes_and_no_stay_as_written(write_yaml):
    suite = load_suite(
        write_yaml(
            VALID.replace("text: hello", "text: NO").replace(
                "expected: bonjour",
                "expected: {refund: yes, alerts: off, paid: true, title: true story}",
            )
        )
    )
    [case] = suite.cases
    assert case.expected == {"refund": "yes", "alerts": "off", "paid": True, "title": "true story"}
    # The country code used to reach the prompt as "False".
    assert suite.variants[0].render(case.vars)[1] == "Translate: NO"


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        # Read as 750, 668, 7, 90.5 and 15550100, so no reply could match them.
        ("12:30", "12:30"),
        ("01234", "01234"),
        ("007", "007"),
        ("1:30.5", "1:30.5"),
        ("+15550100", "+15550100"),
        ("00.5", "00.5"),
        # Still numbers.
        ("0", 0),
        ("-42", -42),
        ("1_000", 1000),
        ("0x1F", 31),
        ("0.25", 0.25),
        (".5", 0.5),
        ("3.", 3.0),
        ("1.5e+3", 1500.0),
    ],
)
def test_times_codes_and_phone_numbers_stay_as_written(write_yaml, written, expected):
    suite = load_suite(write_yaml(VALID.replace("text: hello", f"text: {written}")))
    value = suite.cases[0].vars["text"]
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("    expected: bonjour\n", "    expected: bonjour\n    expected: salut\n", "'expected'"),
        ("cases:\n", "cases:\n  - {id: lost, expected: x}\ncases:\n", "'cases'"),
        ("    expected: bonjour\n", "    expected: {a: 1, b: 2, a: 3}\n", "'a'"),
    ],
)
def test_a_key_given_twice_is_refused(write_yaml, old, new, message):
    # YAML takes the last one, so the cases of the first list were never run.
    with pytest.raises(SuiteError, match=rf"{message} is given twice, on lines \d+ and \d+"):
        load_suite(write_yaml(VALID.replace(old, new)))


def test_a_merged_key_can_be_changed(write_yaml):
    first = VALID.replace("    expected: bonjour\n", "    expected: &a {x: 1, y: 2}\n")
    second = "  - {id: two, vars: {language: F, text: b}, expected: {<<: *a, x: 3}}\n"
    suite = load_suite(write_yaml(first.replace("scorers:\n", second + "scorers:\n")))
    assert suite.cases[1].expected == {"x": 3, "y": 2}


def test_scorer_switches_still_accept_yes_and_no(write_yaml):
    text = VALID.replace(
        "  - type: exact_match", "  - type: exact_match\n    params: {case_sensitive: SWITCH}"
    )
    for word, expected in (("yes", True), ("no", False), ("false", False)):
        [spec] = load_suite(write_yaml(text.replace("SWITCH", word))).scorers
        assert build_scorer(spec.type, spec.params).case_sensitive is expected


def test_variant_without_system_prompt():
    assert Variant(name="v", template="{{ x }}!").render({"x": "hi"}) == (None, "hi!")


def test_a_template_cannot_run_code(write_yaml, tmp_path):
    # Loading a suite renders its templates, so this used to make the folder before any request.
    target = tmp_path / "made-by-a-template"
    path = write_yaml(
        f"""
        name: hostile
        variants:
          - name: v
            template: >-
              {{{{ q }}}}
              {{{{ cycler.__init__.__globals__.os.mkdir('{target.as_posix()}') }}}}
        cases:
          - {{id: a, vars: {{q: hi}}, expected: x}}
        scorers:
          - type: exact_match
        """
    )
    with pytest.raises(SuiteError, match="unsafe"):
        load_suite(path)
    assert not target.exists()
