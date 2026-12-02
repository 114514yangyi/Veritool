"""OOD evaluation: held-out tool families.

The training split removes 1,536 tool names entirely, so a model that memorised names cannot
pass here. Execution is unavailable for unseen tools, so scoring stops at the three levels that
do not need an environment: the output parses, the tool name exists in the offered set, and the
arguments match the reference call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..verifier import extract_calls, tool_schema
from ..verifier.schema import normalize


def load_ood(path: Path | str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _tool_map(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {t["name"]: t for t in tools}


def _values_match(actual: Any, expected: Any) -> bool:
    if isinstance(actual, str) and isinstance(expected, str):
        return actual.strip().lower() == expected.strip().lower()
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(actual) - float(expected)) < 1e-6
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(_values_match(a, e) for a, e in zip(actual, expected))
    return actual == expected


def _arguments_match(actual: dict[str, Any], expected: dict[str, Any]) -> tuple[bool, list[str]]:
    problems: list[str] = []
    for key, value in expected.items():
        if key not in actual:
            problems.append(f"missing {key}")
        elif not _values_match(actual[key], value):
            problems.append(f"{key}: {actual[key]!r} != {value!r}")
    extra = [k for k in actual if k not in expected]
    if extra:
        problems.append(f"extra {extra}")
    return (not problems), problems


def score_record(record: dict[str, Any], output: str) -> dict[str, Any]:
    calls, parse_error = extract_calls(output)
    expected_messages = record["messages"]
    target = record.get("target", "call")
    reference_call = None
    for message in expected_messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            reference_call = message["tool_calls"][0]
            break

    if target != "call" or reference_call is None:
        # text / abstain: the correct behaviour is not to call a tool
        ok = len(calls) == 0
        return {
            "id": record["id"],
            "source": record.get("source", ""),
            "target": target,
            "parsed": parse_error is None,
            "name_ok": ok,
            "schema_ok": ok,
            "args_ok": ok,
            "correct": ok,
            "n_calls": len(calls),
            "problems": [] if ok else [f"called {[c['name'] for c in calls]} when no tool applies"],
        }

    if not calls:
        return {
            "id": record["id"],
            "source": record.get("source", ""),
            "target": target,
            "parsed": False,
            "name_ok": False,
            "schema_ok": False,
            "args_ok": False,
            "correct": False,
            "n_calls": 0,
            "problems": [f"no call produced ({parse_error or 'empty output'})"],
        }

    call = calls[0]
    tools = _tool_map(record["tools"])
    name_ok = call["name"] in tools
    schema_ok = False
    if name_ok:
        import jsonschema

        schema = tool_schema(tools[call["name"]])
        schema_ok = jsonschema.Draft202012Validator(schema).is_valid(call["arguments"])

    args_ok, problems = (
        _arguments_match(call["arguments"], reference_call["arguments"]) if name_ok else (False, ["wrong tool"])
    )
    if name_ok and call["name"] != reference_call["name"]:
        problems.insert(0, f"expected {reference_call['name']!r}")

    return {
        "id": record["id"],
        "source": record.get("source", ""),
        "target": target,
        "parsed": True,
        "name_ok": name_ok,
        "schema_ok": schema_ok,
        "args_ok": args_ok,
        "correct": name_ok and schema_ok and args_ok and call["name"] == reference_call["name"],
        "n_calls": len(calls),
        "problems": problems,
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    n = len(rows)
    calls = [r for r in rows if r["target"] == "call"]
    # Name/schema/argument rates only make sense on tasks that expect a call; counting
    # abstention rows as "schema valid" would inflate all three.
    call_n = max(1, len(calls))
    return {
        "n": n,
        "call_tasks": len(calls),
        "parse_rate": sum(r["parsed"] for r in rows) / n,
        "name_accuracy": sum(r["name_ok"] for r in calls) / call_n,
        "schema_valid_rate": sum(r["schema_ok"] for r in calls) / call_n,
        "argument_match_rate": sum(r["args_ok"] for r in calls) / call_n,
        "correct": sum(r["correct"] for r in rows) / n,
        "abstain_rate": (
            sum(r["correct"] for r in rows if r["target"] != "call") / (n - len(calls))
            if n - len(calls)
            else float("nan")
        ),
    }
