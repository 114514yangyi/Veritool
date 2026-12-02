from __future__ import annotations

from veritool.verifier import score_output

TOOLS = [
    {
        "name": "get_order",
        "description": "Look up an order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    }
]
REF = {"name": "get_order", "arguments": {"order_id": "O-1001"}}
GOOD = '{"name": "get_order", "arguments": {"order_id": "O-1001"}}'


def test_no_call_scores_zero():
    assert score_output("I cannot help with that.", TOOLS, REF) == 0


def test_exact_reference_scores_four():
    assert score_output(GOOD, TOOLS, REF) == 4


def test_right_tool_wrong_arguments_scores_two():
    # 1 (has call) + 1 (name) + 1 (schema valid) = 3, but arguments differ → still 3
    assert score_output('{"name": "get_order", "arguments": {"order_id": "O-9"}}', TOOLS, REF) == 3


def test_missing_required_argument_fails_schema():
    assert score_output('{"name": "get_order", "arguments": {}}', TOOLS, REF) == 2


def test_wrong_tool_name_scores_low():
    assert score_output('{"name": "cancel_order", "arguments": {"order_id": "O-1001"}}', TOOLS, REF) == 1


def test_extra_arguments_are_penalised():
    # 1 call + 1 name + 1 schema = 3; no exact-arguments point; −1 for the extra key → 2
    assert score_output(
        '{"name": "get_order", "arguments": {"order_id": "O-1001", "unused": 1}}', TOOLS, REF
    ) == 2
