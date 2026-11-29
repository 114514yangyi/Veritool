from __future__ import annotations

from veritool.eval.bfcl import Case, aggregate, load_cases, score_case, values_match


def _case(gt, tools=None) -> Case:
    return Case(id="x", user_message="do it", tools=tools or [], ground_truth=gt, category="simple_python")


def test_strings_follow_bfcl_standardisation():
    # BFCL strips spaces and ",./-_*^" before comparing strings
    assert values_match("3x^2 + 2x - 1", ["3x**2 + 2x - 1"])
    assert values_match("April 1, 2024", ["April 1 2024"])
    assert not values_match("meters", ["units", ""])


def test_acceptable_value_lists_are_respected():
    assert values_match("units", ["units", ""])
    assert values_match("", ["units", ""])
    assert values_match(5, ["5"])
    assert not values_match("meters", ["units", ""])


def test_correct_call_scores_one():
    gt = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]
    row = score_case(_case(gt), [{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5, "unit": "units"}}])
    assert row["call_correct"] and row["strict_correct"]


def test_optional_argument_may_be_omitted():
    # BFCL writes ["", 0] to mean "this argument may be left out"
    gt = [{"math.hypot": {"x": [4], "y": [5], "z": ["", 0]}}]
    row = score_case(_case(gt), [{"name": "math.hypot", "arguments": {"x": 4, "y": 5}}])
    assert row["call_correct"] is True


def test_wrong_argument_fails_but_is_reported():
    gt = [{"calculate_triangle_area": {"base": [10], "height": [5]}}]
    row = score_case(_case(gt), [{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 7}}])
    assert not row["call_correct"]
    assert any("height" in p for p in row["problems"])


def test_extra_arguments_fail_strict_but_pass_lenient():
    gt = [{"f": {"a": [1]}}]
    row = score_case(_case(gt), [{"name": "f", "arguments": {"a": 1, "unused": 2}}])
    assert row["call_correct"] is True
    assert row["strict_correct"] is False


def test_irrelevance_requires_no_call():
    case = Case(id="i", user_message="area of a triangle", tools=[], ground_truth=None, category="irrelevance")
    assert score_case(case, [])["call_correct"] is True
    assert score_case(case, [{"name": "bmi", "arguments": {}}])["call_correct"] is False


def test_parallel_case_needs_every_expected_call():
    gt = [{"a": {"x": [1]}}, {"b": {"y": [2]}}]
    both = [{"name": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": {"y": 2}}]
    one = [{"name": "a", "arguments": {"x": 1}}]
    assert score_case(_case(gt), both)["call_correct"]
    assert not score_case(_case(gt), one)["call_correct"]


def test_loader_reads_pinned_bfcl_data():
    cases = load_cases("simple_python", limit=3)
    assert len(cases) == 3
    assert all(c.ground_truth for c in cases)
    assert cases[0].tools and cases[0].user_message


def test_failure_kinds_are_structured():
    gt = [{"f": {"a": [1], "b": ["x"]}}]
    cases = {
        "no_call": [],
        "wrong_tool": [{"name": "g", "arguments": {"a": 1}}],
        "missing_argument": [{"name": "f", "arguments": {"a": 1}}],
        "wrong_value": [{"name": "f", "arguments": {"a": 9, "b": "x"}}],
        "extra_arguments": [{"name": "f", "arguments": {"a": 1, "b": "x", "junk": 2}}],
    }
    expected = {
        "no_call": "no_call",
        "wrong_tool": "wrong_tool",
        "missing_argument": "missing_argument",
        "wrong_value": "wrong_value",
        "extra_arguments": "extra_arguments",
    }
    for name, calls in cases.items():
        row = score_case(_case(gt), calls)
        assert row["failure_kind"] == expected[name], (name, row["failure_kind"])


def test_partial_parallel_case_is_labelled():
    gt = [{"a": {"x": [1]}}, {"b": {"y": [2]}}]
    row = score_case(_case(gt), [{"name": "a", "arguments": {"x": 1}}])
    assert row["call_correct"] is False
    assert row["failure_kind"] == "partial"


def test_correct_case_is_labelled_ok():
    gt = [{"f": {"a": [1]}}]
    row = score_case(_case(gt), [{"name": "f", "arguments": {"a": 1}}])
    assert row["failure_kind"] == "ok"
    assert row["failure_kinds"] == []


def test_aggregate_reports_abstention_separately():
    rows = [
        {"expects_call": True, "parsed": True, "call_correct": 1, "strict_correct": 1, "n_calls": 1},
        {"expects_call": False, "parsed": True, "call_correct": 0, "strict_correct": 0, "n_calls": 1},
    ]
    out = aggregate(rows)
    assert out["n"] == 2
    assert out["abstain_rate_on_irrelevance"] == 0.0
