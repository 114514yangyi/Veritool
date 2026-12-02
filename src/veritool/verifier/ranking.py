"""Ranking completions for preference pairs.

The verifier already knows how to judge one output. Ranking reuses that judgement against the
reference call in the training data, so a pair is built from evidence rather than from a
model's opinion of itself.

    no call                       → 0
    has a call                    → 1
    tool name matches             → +1
    arguments valid per schema    → +1
    arguments equal the reference → +1
    extra arguments               → −1
"""

from __future__ import annotations

from typing import Any

import jsonschema

from .parse import extract_calls
from .schema import tool_schema


def score_output(text: str, tools: list[dict[str, Any]], reference: dict[str, Any] | None) -> int:
    calls, _ = extract_calls(text)
    if not calls:
        return 0
    call = calls[0]
    score = 1
    by_name = {tool["name"]: tool for tool in tools}
    name_matches = bool(reference) and call["name"] == reference["name"]
    if name_matches:
        score += 1
    if call["name"] in by_name:
        try:
            valid = jsonschema.Draft202012Validator(tool_schema(by_name[call["name"]])).is_valid(call["arguments"])
        except Exception:  # a malformed schema is a data defect, not a model failure
            valid = False
        if valid:
            score += 1
    if name_matches:
        expected = reference.get("arguments", {})
        if call["arguments"] == expected:
            score += 1
        if any(key not in expected for key in call["arguments"]):
            score -= 1
    return score
