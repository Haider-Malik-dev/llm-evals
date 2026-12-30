import json

import pytest
from conftest import case

from llmevals.provider import Completion, FakeProvider
from llmevals.scorers import build_scorer, extract_last_number


def score(scorer_type: str, output: str, expected=None, **params):
    return build_scorer(scorer_type, params).score(output, case(expected))


def test_exact_match_normalises_case_and_whitespace():
    assert score("exact_match", "  Paris \n", "paris").value == 1.0
    assert score("exact_match", "Paris", "paris", case_sensitive=True).value == 0.0
    assert score("exact_match", "Paris.", "paris").value == 0.0
    assert score("exact_match", "Paris.", "paris", strip_punctuation=True).value == 1.0


def test_contains_scores_fraction_found():
    result = score("contains", "Refund issued for ORD-1", values=["refund", "ORD-1", "apology"])
    assert result.value == pytest.approx(2 / 3)
    assert "apology" in result.reason


def test_contains_falls_back_to_expected():
    assert score("contains", "the capital is Paris", ["Paris"]).value == 1.0
    assert score("contains", "the capital is Lyon", "Paris").value == 0.0


def test_contains_accepts_a_single_number():
    # `expected: 42` used to fail every case with "'int' object is not iterable".
    assert score("contains", "The answer is 42.", 42).value == 1.0
    assert score("contains", "The answer is 41.", 42).reason == "missing: 42"
    assert score("contains", "It costs 3.5 euros", values=3.5).value == 1.0
    assert score("not_contains", "Copyright 2024", values=2024).value == 0.0


def test_not_contains():
    assert score("not_contains", "Sure thing", values=["Here is a summary"]).value == 1.0
    bad = score("not_contains", "HERE IS A SUMMARY: ...", values=["here is a summary"])
    assert bad.value == 0.0 and "here is a summary" in bad.reason


def test_regex():
    assert score("regex", "Answer: 42", pattern=r"^Answer: \d+$").value == 1.0
    assert score("regex", "answer: 42", pattern=r"^Answer", ignore_case=True).value == 1.0
    assert score("regex", "42", pattern=r"^Answer").value == 0.0
    with pytest.raises(ValueError, match="invalid regex"):
        build_scorer("regex", {"pattern": "("})


def test_regex_fullmatch_ignores_surrounding_whitespace_only():
    assert score("regex", "  high\n", pattern="low|medium|high", fullmatch=True).value == 1.0
    result = score("regex", "Priority: high", pattern="low|medium|high", fullmatch=True)
    assert result.value == 0.0
    assert score("regex", "Priority: high", pattern="low|medium|high").value == 1.0


def test_regex_dotall_lets_dot_cross_lines():
    output = "<answer>\nline one\nline two\n</answer>"
    assert score("regex", output, pattern="<answer>.*</answer>").value == 0.0
    assert score("regex", output, pattern="<answer>.*</answer>", dotall=True).value == 1.0


def test_regex_negate_fails_on_a_forbidden_match():
    pattern = r"\btodo\b|\[insert [^]]*\]"
    bad = score("regex", "Dear [Insert name], ...", pattern=pattern, ignore_case=True, negate=True)
    assert bad.value == 0.0 and "forbidden match '[Insert name]'" in bad.reason
    good = score("regex", "Refund approved.", pattern=pattern, ignore_case=True, negate=True)
    assert good.value == 1.0


@pytest.mark.parametrize(
    ("output", "value"),
    [
        ("Reasoning: the card was charged twice.\nCategory: Billing", 1.0),
        ("Category:   billing  ", 1.0),
        ("Category: technical", 0.0),
        ("I think it's billing", 0.0),
    ],
)
def test_regex_group_compares_capture_with_expected(output, value):
    assert score("regex", output, "billing", pattern=r"Category:\s*(\w+)", group=1).value == value


def test_regex_group_reasons_and_named_groups():
    result = score("regex", "Category: technical", "billing", pattern=r"Category: (\w+)", group=1)
    assert result.reason == "captured 'technical', expected 'billing'"
    named = score("regex", "Answer: B", "b", pattern=r"Answer: (?P<choice>[A-D])", group="choice")
    assert named.value == 1.0
    strict = score(
        "regex", "Answer: B", "b", pattern=r"Answer: ([A-D])", group=1, case_sensitive=True
    )
    assert strict.value == 0.0
    optional = score("regex", "Answer:", "b", pattern=r"Answer:(?: (\w))?", group=1)
    assert optional.value == 0.0 and "did not take part" in optional.reason


def test_regex_group_needs_expected_only_when_set():
    assert build_scorer("regex", {"pattern": "x"}).requires_expected is False
    assert build_scorer("regex", {"pattern": "(x)", "group": 1}).requires_expected is True


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"pattern": "(x)", "group": 2}, "has no group 2"),
        ({"pattern": "(?P<a>x)", "group": "b"}, "has no group 'b'"),
        ({"pattern": "(x)", "group": 1, "negate": True}, "cannot be combined"),
    ],
)
def test_regex_bad_group_params(params, message):
    with pytest.raises(ValueError, match=message):
        build_scorer("regex", params)


def test_json_valid_accepts_code_fences():
    assert score("json_valid", '```json\n{"a": 1}\n```').value == 1.0
    assert score("json_valid", "{'a': 1}").value == 0.0


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_json_scorers_reject_constants_that_are_not_json(constant):
    output = f'{{"a": {constant}}}'
    result = score("json_valid", output)
    assert result.value == 0.0
    assert result.reason == f"invalid JSON: {constant} is not JSON at line 1 col 7"
    assert score("json_schema", output, schema={"type": "object"}).value == 0.0
    assert score("json_fields", output, {"a": 1}).reason == f"invalid JSON: {constant} is not JSON"


@pytest.mark.parametrize(
    ("scorer_type", "params", "expected"),
    [
        ("json_valid", {}, None),
        ("json_schema", {"schema": {"type": "object"}}, None),
        ("json_fields", {}, {"a": 1}),
    ],
)
def test_json_scorers_can_reject_code_fences(scorer_type, params, expected):
    fenced = '```json\n{"a": 1}\n```'
    assert score(scorer_type, fenced, expected, **params).value == 1.0
    result = score(scorer_type, fenced, expected, allow_fence=False, **params)
    assert result.value == 0.0 and "code fence" in result.reason
    assert score(scorer_type, '{"a": 1}', expected, allow_fence=False, **params).value == 1.0


def test_json_schema_reports_the_failing_path():
    schema = {
        "type": "object",
        "properties": {"priority": {"enum": ["low", "high"]}},
        "required": ["priority"],
    }
    assert score("json_schema", '{"priority": "low"}', schema=schema).value == 1.0
    result = score("json_schema", '{"priority": "meh"}', schema=schema)
    assert result.value == 0.0 and "priority" in result.reason
    with pytest.raises(ValueError, match="invalid JSON schema"):
        build_scorer("json_schema", {"schema": {"type": "nonsense"}})


def test_json_schema_checks_formats_by_default():
    schema = {
        "type": "object",
        "properties": {"email": {"type": "string", "format": "email"}, "on": {"format": "date"}},
    }
    valid = score("json_schema", '{"email": "a@example.com", "on": "2026-03-01"}', schema=schema)
    assert valid.value == 1.0
    bad_email = score("json_schema", '{"email": "not an email"}', schema=schema)
    assert bad_email.value == 0.0 and "email: 'not an email' is not a 'email'" in bad_email.reason
    bad_date = score("json_schema", '{"on": "2026-02-30"}', schema=schema)
    assert bad_date.value == 0.0 and "on:" in bad_date.reason
    unchecked = score("json_schema", '{"email": "nope"}', schema=schema, check_formats=False)
    assert unchecked.value == 1.0


def test_json_schema_counts_every_error_and_reports_the_best_one():
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    result = score("json_schema", '{"a": "x", "c": 1}', schema=schema)
    assert result.value == 0.0
    assert result.reason.startswith("3 schema error(s); ")
    assert score("json_schema", "[]", schema=schema).reason.endswith(
        "(root): [] is not of type 'object'"
    )


@pytest.mark.parametrize(
    ("actual", "expected", "same"),
    [
        (1, True, False),
        (False, 0, False),
        ([0, 1], [False, 1], False),
        ({"paid": 1}, {"paid": True}, False),
        ([1], [1, 2], False),
        (True, True, True),
        (12, 12.0, True),
        ({"tags": ["a"], "paid": False}, {"paid": False, "tags": ["a"]}, True),
    ],
)
def test_json_fields_tells_booleans_from_numbers(actual, expected, same):
    result = score("json_fields", json.dumps({"field": actual}), {"field": expected})
    assert result.value == (1.0 if same else 0.0)


def test_json_fields_partial_credit():
    expected = {"category": "billing", "priority": "high", "amount": 12.5}
    output = json.dumps({"category": "Billing", "priority": "low"})
    result = score("json_fields", output, expected)
    assert result.value == pytest.approx(1 / 3)
    assert "priority: expected 'high'" in result.reason and "amount: missing" in result.reason
    assert score("json_fields", output, expected, fields=["category"]).value == 1.0
    assert score("json_fields", "[1, 2]", expected).value == 0.0


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("Answer: 1,234.5", 1234.5),
        ("from -3 we add 10 to get 7.", 7.0),
        ("it is -0.25", -0.25),
        ("it is \u22120.25", -0.25),  # the typographic minus sign
        ("5\u22127 days", 7.0),
        ("no digits here", None),
        ("about 1.5e3 grams", 1500.0),
        ("a ratio of 2E-2", 0.02),
        ("the range is 5-7", 7.0),
        ("COVID-19", 19.0),
        ("figures for Q4", None),
        ("lists like 1,2,3", 3.0),
        ("1,000,000 rows", 1_000_000.0),
        ("not grouped: 12,3456", 3456.0),
        ("just .5", 0.5),
        ("version 3.14.15", 3.14),
    ],
)
def test_extract_last_number(text, number):
    assert extract_last_number(text) == number


def test_numeric_tolerance():
    assert score("numeric", "so the total is $36.20", 36.2).value == 1.0
    assert score("numeric", "36.25", 36.2, tolerance=0.01).value == 0.0
    assert score("numeric", "101", 100, tolerance=0.02, relative=True).value == 1.0
    assert score("numeric", "none", 1).reason == "no number in output"


def test_numeric_tolerance_boundaries():
    assert score("numeric", "36.21", 36.2, tolerance=0.01).value == 1.0
    assert score("numeric", "103", 100, tolerance=0.02, relative=True).value == 0.0
    assert score("numeric", "-4", -4).value == 1.0
    assert score("numeric", "4", -4).value == 0.0
    assert score("numeric", "1,234,567", 1234567).value == 1.0


@pytest.mark.parametrize(
    ("output", "expected", "tolerance"),
    [("19.99", 20, 0.01), ("1.01", 1, 0.01), ("1.1", 1, 0.1), ("12345678.90", 12345678.91, 0.01)],
)
def test_numeric_gap_equal_to_the_tolerance_passes(output, expected, tolerance):
    # As floats, 20 - 19.99 is 0.010000000000001563, so this used to fail with the reason
    # "off by 0.01, tolerance 0.01".
    assert score("numeric", output, expected, tolerance=tolerance).value == 1.0


def test_numeric_relative_tolerance_is_a_share_of_expected():
    # It used to be a share of whichever number was larger, so 190 was within 50% of 100.
    assert score("numeric", "150", 100, tolerance=0.5, relative=True).value == 1.0
    assert score("numeric", "50", 100, tolerance=0.5, relative=True).value == 1.0
    assert score("numeric", "190", 100, tolerance=0.5, relative=True).value == 0.0
    assert score("numeric", "-111", -100, tolerance=0.1, relative=True).value == 0.0


def test_numeric_failure_reason_shows_the_gap():
    result = score("numeric", "36.25", 36.2, tolerance=0.01)
    assert result.reason == "got 36.25, expected 36.2 (off by 0.05, tolerance 0.01)"
    rel = score("numeric", "110", 100, tolerance=0.05, relative=True)
    assert rel.reason == "got 110, expected 100 (off by 10, relative tolerance 0.05)"
    assert score("numeric", "1234567", 1234567).reason == "got 1234567, expected 1234567"


@pytest.mark.parametrize(
    ("expected", "value"),
    [("3.50", 1.0), ("$3.50", 1.0), ("3.5 dollars", 1.0), ("1,234", 0.0), (3.5, 1.0)],
)
def test_numeric_accepts_numeric_strings_as_expected(expected, value):
    assert score("numeric", "change: 3.50", expected).value == value


@pytest.mark.parametrize("expected", [True, "three", "3 or 4", [3], None])
def test_numeric_rejects_non_numbers_as_expected(expected):
    result = build_scorer("numeric", {}).score("3", case(expected))
    assert result.value == 0.0 and "is not a number" in result.reason


def test_numeric_pattern_takes_the_number_from_the_last_match():
    output = "Answer: 12 was my first guess.\nAnswer: 15\nHope that helps with your 2 questions."
    assert score("numeric", output, 2).value == 1.0  # the plain last-number rule is fooled
    assert score("numeric", output, 15, pattern=r"Answer:\s*(\S+)").value == 1.0
    assert score("numeric", output, 15, pattern=r"Answer: \d+").value == 1.0
    missing = score("numeric", "15", 15, pattern=r"Answer:\s*(\S+)")
    assert missing.value == 0.0 and missing.reason == r"no match for /Answer:\s*(\S+)/"
    no_number = score("numeric", "Answer: fifteen", 15, pattern=r"Answer:\s*(\S+)")
    assert (
        no_number.value == 0.0 and "no number in matched text 'Answer: fifteen'" in no_number.reason
    )


def test_numeric_bad_params():
    with pytest.raises(ValueError, match="tolerance cannot be negative"):
        build_scorer("numeric", {"tolerance": -0.1})
    with pytest.raises(ValueError, match="invalid regex"):
        build_scorer("numeric", {"pattern": "("})


def test_unknown_scorer_and_bad_params():
    with pytest.raises(ValueError, match="unknown scorer 'fuzzy'"):
        build_scorer("fuzzy", {})
    with pytest.raises(ValueError, match="bad params"):
        build_scorer("exact_match", {"ignore_case": True})


async def test_llm_judge_maps_score_and_sends_structured_request():
    provider = FakeProvider(lambda r: json.dumps({"reasoning": "Covers it.", "score": 4}))
    judge = build_scorer("llm_judge", {"rubric": "Is it short?"}, provider)
    result = await judge.ascore("A summary.", case("key points", text="Long source."))

    assert result.value == 0.75
    assert result.reason == "4/5 - Covers it."
    request = provider.calls[0]
    assert request.effort == "low"
    assert request.output_schema["required"] == ["reasoning", "score"]
    assert "Is it short?" in request.prompt and "Long source." in request.prompt
    assert "<reference>\nkey points" in request.prompt


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ("not json", "unusable judge output"),
        (json.dumps({"reasoning": "x", "score": 9}), "unusable judge output"),
        (Completion("", "claude-opus-5-5", "refusal", refusal_category="cyber"), "category: cyber"),
    ],
)
async def test_llm_judge_bad_replies_score_zero(reply, reason):
    judge = build_scorer("llm_judge", {"rubric": "r"}, FakeProvider(lambda request: reply))
    result = await judge.ascore("output", case())
    assert result.value == 0.0 and reason in result.reason


@pytest.mark.parametrize(
    ("value", "output", "found"),
    [
        ("30 days", "Refunds take 30\ndays.", True),
        ("New York", "in New\u00a0York", True),
        ("I can't help", "Sorry, I can\u2019t help with that.", True),
        ('the "Pro" plan', "On the \u201cPro\u201d plan", True),
        ("sign-in", "the sign\u2011in page", True),
        ("caf\u00e9", "the cafe\u0301 on the corner", True),
        # Written on purpose, so not touched.
        ("\n", "one line only", False),
        ("\n", "two\nlines", True),
        ("\n- ", "a list:\n- item", True),
        ("  ", "single spaces here", False),
        (" not", "notable", False),
        ("\u201c", 'a "straight" quote', False),
        ("\u201c", "a \u201ccurly\u201d quote", True),
        ("", "anything", True),
    ],
)
def test_words_are_found_however_they_are_typeset(value, output, found):
    # A forbidden phrase got past not_contains if the reply wrapped in the middle of it.
    assert score("contains", output, values=[value]).value == float(found)
    assert score("not_contains", output, values=[value]).value == float(not found)


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("\u201cParis\u201d\u2026", "Paris"),
        ("\u06c1\u0627\u06ba\u06d4", "\u06c1\u0627\u06ba"),  # an Urdu full stop
        ("\u662f\u3002", "\u662f"),  # a Chinese one
        ("It\u2019s $5!", "it's 5"),
    ],
)
def test_strip_punctuation_covers_every_script(output, expected):
    assert score("exact_match", output, expected, strip_punctuation=True).value == 1.0


def test_curly_quotes_match_in_exact_match_json_fields_and_a_regex_group():
    reply = "It\u2019s fine"
    assert score("exact_match", reply, "It's fine").value == 1.0
    assert score("json_fields", json.dumps({"note": reply}), {"note": "it's fine"}).value == 1.0
    assert score("regex", f"Note: {reply}", "it's fine", pattern="Note: (.+)", group=1).value == 1.0
    assert score("exact_match", "It's fine", reply).value == 0.0  # the suite asks for the curly one


def test_json_fields_ignores_case_inside_lists_and_objects():
    # Only text at the top level was compared without case, so ["billing"] failed ["Billing"].
    expected = {"tags": ["Billing", "Refund"], "customer": {"name": "Ada King", "vip": True}}
    reply = '{"tags": ["billing", "refund"], "customer": {"name": "ada  king", "vip": true}}'
    assert score("json_fields", reply, expected).value == 1.0
    assert score("json_fields", reply, expected, case_sensitive=True).value == 0.0
    swapped = '{"tags": ["refund", "billing"], "customer": {"name": "ada king", "vip": 1}}'
    result = score("json_fields", swapped, expected)
    assert result.value == 0.0  # order still counts, and 1 is still not true
    assert "tags" in result.reason and "customer" in result.reason
