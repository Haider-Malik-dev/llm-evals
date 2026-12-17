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


def test_json_valid_accepts_code_fences():
    assert score("json_valid", '```json\n{"a": 1}\n```').value == 1.0
    assert score("json_valid", "{'a': 1}").value == 0.0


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
        ("no digits here", None),
    ],
)
def test_extract_last_number(text, number):
    assert extract_last_number(text) == number


def test_numeric_tolerance():
    assert score("numeric", "so the total is $36.20", 36.2).value == 1.0
    assert score("numeric", "36.25", 36.2, tolerance=0.01).value == 0.0
    assert score("numeric", "101", 100, tolerance=0.02, relative=True).value == 1.0
    assert score("numeric", "none", 1).reason == "no number in output"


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
