from __future__ import annotations

import json

from veritool.eval.ood import aggregate, load_ood, score_record

TOOLS = [
    {
        "name": "GetCompetitions",
        "description": "List competitions.",
        "parameters": {"type": "object", "properties": {"region": {"type": "string"}}, "required": ["region"]},
    },
    {
        "name": "Search Competition API",
        "description": "Search competitions.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
]


def _record(target="call", call=None, tools=None) -> dict:
    messages = [{"role": "user", "content": "show me competitions"}]
    if call:
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
    else:
        messages.append({"role": "assistant", "content": "not available"})
    return {
        "id": "r1",
        "source": "toolace",
        "tools": tools or TOOLS,
        "messages": messages,
        "target": target,
    }


CALL = {"name": "GetCompetitions", "arguments": {"region": "us"}}


def test_exact_call_is_correct():
    row = score_record(_record(call=CALL), '{"name": "GetCompetitions", "arguments": {"region": "us"}}')
    assert row["correct"] is True
    assert row["name_ok"] and row["schema_ok"] and row["args_ok"]


def test_missing_argument_is_reported():
    row = score_record(_record(call=CALL), '{"name": "GetCompetitions", "arguments": {}}')
    assert row["correct"] is False
    assert row["schema_ok"] is False
    assert any("missing region" in p for p in row["problems"])


def test_wrong_tool_name_is_not_correct():
    row = score_record(_record(call=CALL), '{"name": "Search Competition API", "arguments": {"query": "us"}}')
    assert row["correct"] is False
    assert row["name_ok"] is True
    assert any("expected" in p for p in row["problems"])


def test_unparseable_output_counts_as_failure():
    row = score_record(_record(call=CALL), "I cannot do that.")
    assert row["parsed"] is False
    assert row["correct"] is False


def test_abstain_task_passes_only_with_no_call():
    record = _record(target="text")
    assert score_record(record, "Sorry, I cannot help.")["correct"] is True
    assert score_record(record, '{"name": "GetCompetitions", "arguments": {"region": "us"}}')["correct"] is False


def test_aggregate_reports_each_level():
    rows = [
        score_record(_record(call=CALL), '{"name": "GetCompetitions", "arguments": {"region": "us"}}'),
        score_record(_record(call=CALL), '{"name": "GetCompetitions", "arguments": {}}'),
        score_record(_record(target="text"), "no"),
    ]
    out = aggregate(rows)
    assert out["n"] == 3
    # two of three rows are correct: the exact call and the abstention
    assert out["correct"] == 2 / 3
    assert out["name_accuracy"] == 1.0
    assert out["schema_valid_rate"] == 0.5, "the missing-argument row is not schema valid"
    assert out["abstain_rate"] == 1.0


def test_loader_reads_jsonl(tmp_path):
    path = tmp_path / "ood.jsonl"
    path.write_text(json.dumps(_record(call=CALL)) + "\n", encoding="utf-8")
    rows = load_ood(path)
    assert len(rows) == 1 and rows[0]["id"] == "r1"
