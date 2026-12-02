"""Tests for the verifier.

The tool set and the fixtures below are taken from the BFCL v4 shapes that motivated each
check: relaxed type names, a missing required argument, an enum, and an execution refusal.
"""

from __future__ import annotations

import pytest

from veritool.verifier import build_pairs, extract_calls, normalize, verify, verify_all

TOOLS = [
    {
        "name": "move_file",
        "description": "Move a file between directories.",
        "parameters": {
            "type": "dict",
            "properties": {
                "source": {"type": "str", "description": "Document directory"},
                "destination": {"type": "str", "description": "Temp directory"},
                "overwrite": {"type": "bool", "description": "Replace an existing file"},
            },
            "required": ["source", "destination"],
        },
    },
    {
        "name": "set_priority",
        "description": "Set priority.",
        "parameters": {
            "type": "dict",
            "properties": {"ticket_id": {"type": "str"}, "priority": {"type": "str", "enum": ["low", "normal", "high"]}},
            "required": ["ticket_id", "priority"],
        },
    },
]


def _executor(name, args):
    if name == "move_file" and args.get("destination") == "/readonly":
        return {"ok": False, "error": "destination is read-only"}
    return {"ok": True}


def test_relaxed_bfcl_types_are_normalised():
    schema = normalize(TOOLS[0]["parameters"])
    assert schema["type"] == "object"
    assert schema["properties"]["source"]["type"] == "string"
    assert schema["properties"]["overwrite"]["type"] == "boolean"


def test_valid_call_passes_all_four_levels():
    out = verify({"name": "move_file", "arguments": {"source": "document", "destination": "temp"}}, TOOLS, _executor)
    assert out.parsed and out.tool_name_ok and out.schema_ok and out.execution_ok
    assert out.error_type == "ok"
    assert out.score == 4


def test_missing_argument_is_named_not_just_flagged():
    out = verify({"name": "move_file", "arguments": {"source": "document"}}, TOOLS, _executor)
    assert out.schema_ok is False
    assert out.error_type == "missing_required_argument"
    assert out.missing == ["destination"]
    assert out.recoverable


def test_type_mismatch_is_distinguished_from_missing():
    out = verify({"name": "move_file", "arguments": {"source": 1, "destination": "temp"}}, TOOLS, _executor)
    assert out.error_type == "type_mismatch"


def test_enum_violation_is_its_own_error():
    out = verify({"name": "set_priority", "arguments": {"ticket_id": "T-1", "priority": "urgent"}}, TOOLS)
    assert out.error_type == "enum_mismatch"


def test_unknown_tool_is_not_recoverable_by_retry():
    out = verify({"name": "delete_everything", "arguments": {}}, TOOLS)
    assert out.error_type == "unknown_tool"
    assert out.recoverable is False


def test_parse_error_is_not_a_wrong_answer():
    out = verify("I think you should move the file first.", TOOLS)
    assert out.parsed is False
    assert out.error_type == "parse_error"
    assert out.score == 0


def test_execution_failure_is_reported_separately():
    out = verify({"name": "move_file", "arguments": {"source": "document", "destination": "/readonly"}}, TOOLS, _executor)
    assert out.schema_ok is True
    assert out.execution_ok is False
    assert out.error_type == "execution_error"


def test_openai_and_fenced_shapes_are_both_accepted():
    openai_shape = {
        "role": "assistant",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "move_file", "arguments": '{"source":"a","destination":"b"}'}}],
    }
    calls, err = extract_calls(openai_shape)
    assert err is None and calls[0]["name"] == "move_file"

    fenced = 'Sure.\n```json\n{"name": "move_file", "arguments": {"source": "a", "destination": "b"}}\n```'
    calls, err = extract_calls(fenced)
    assert err is None and calls[0]["arguments"]["destination"] == "b"


def test_parallel_tool_call_blocks_are_all_parsed():
    raw = (
        '<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>\n'
        '<tool_call>\n{"name": "b", "arguments": {"y": 2}}\n</tool_call>'
    )
    calls, err = extract_calls(raw)
    assert err is None
    assert [c["name"] for c in calls] == ["a", "b"]


def test_braces_inside_strings_do_not_break_extraction():
    calls, err = extract_calls('{"name": "f", "arguments": {"z": "}"}}')
    assert err is None and calls[0]["arguments"]["z"] == "}"


def test_verify_all_handles_parallel_calls():
    out = verify_all(
        [{"name": "move_file", "arguments": {"source": "a", "destination": "b"}}, {"name": "set_priority", "arguments": {}}],
        TOOLS,
    )
    assert len(out) == 2
    assert out[0].error_type == "ok"
    assert out[1].error_type == "missing_required_argument"


def test_preference_pairs_prefer_the_executable_answer_and_drop_ties():
    candidates = [
        {"name": "move_file", "arguments": {"source": "a", "destination": "/readonly"}},
        {"name": "move_file", "arguments": {"source": "a", "destination": "b"}},
        {"name": "move_file", "arguments": {"source": "a", "destination": "b"}},
    ]
    pairs = build_pairs("move a to b", candidates, TOOLS, _executor, min_margin=1)
    assert pairs
    assert all(p.chosen_score > p.rejected_score for p in pairs)
    assert all(p.margin >= 1 for p in pairs)


def test_length_ratio_guard_drops_padding_wins():
    verbose = '{"name": "move_file", "arguments": {"source": "a", "destination": "b"}}' + " " * 4000
    terse = '{"name": "move_file", "arguments": {"source": "a", "destination": "c"}}'
    pairs = build_pairs("p", [verbose, terse], TOOLS, _executor, min_margin=0, max_length_ratio=2.0)
    assert pairs == []


def test_messy_type_names_are_cleaned_instead_of_crashing():
    # Public corpora contain values like "str, optional"; passing them to jsonschema raises
    # UnknownType, which used to kill an entire evaluation run.
    assert normalize({"type": "str, optional"}) == {"type": "string"}
    assert normalize({"type": "dict, optional"}) == {"type": "object"}
    assert "type" not in normalize({"type": "mystery"}), "unmappable types are dropped"


def test_verifier_survives_a_messy_schema():
    tools = [{
        "name": "get_quote",
        "description": "quote",
        "parameters": {
            "type": "dict",
            "properties": {"region": {"type": "str, optional"}},
            "required": ["region"],
        },
    }]
    verdict = verify({"name": "get_quote", "arguments": {"region": "UK"}}, tools)
    assert verdict.schema_ok is True
    assert verdict.error_type == "ok"
