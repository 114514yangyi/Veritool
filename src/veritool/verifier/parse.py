"""Extract tool calls from whatever the model actually emitted.

Models in the wild produce at least five shapes: an OpenAI ``tool_calls`` array, a bare
``{"name", "arguments"}`` object, a list of such objects, a fenced JSON block, and a
paragraph of prose with JSON buried in it. The verifier must not treat "I could not find
JSON" as "the model is wrong" — that distinction is the whole point of having a parsed
field separate from the validity fields.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _loads(text: str) -> Any:
    return json.loads(text)


def _first_json_block(text: str) -> Any:
    for candidate in _FENCE.findall(text):
        try:
            return _loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    # brute force: try every balanced {...} or [...] starting position
    for match in re.finditer(r"[\[{]", text):
        start = match.start()
        for end in range(len(text), start, -1):
            chunk = text[start:end]
            try:
                return _loads(chunk)
            except json.JSONDecodeError:
                continue
    return None


def _normalize_call(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    if "tool_calls" in item:
        return None  # handled by the caller
    if "function" in item and isinstance(item["function"], dict):
        fn = item["function"]
        return {"name": fn.get("name", ""), "arguments": fn.get("arguments", {})}
    if "name" in item:
        return {"name": item.get("name", ""), "arguments": item.get("arguments", item.get("parameters", {}))}
    return None


def extract_calls(payload: Any) -> tuple[list[dict[str, Any]], str | None]:
    """Return (calls, parse_error). Calls are guaranteed to be a list of dicts."""
    if isinstance(payload, str):
        parsed = None
        try:
            parsed = _loads(payload.strip())
        except json.JSONDecodeError:
            parsed = _first_json_block(payload)
        if parsed is None:
            return [], "no JSON object found in the response"
        return extract_calls(parsed)

    if isinstance(payload, dict) and "tool_calls" in payload:
        payload = payload["tool_calls"]

    items = payload if isinstance(payload, list) else [payload]
    calls: list[dict[str, Any]] = []
    for item in items:
        call = _normalize_call(item)
        if call is None:
            return [], "unrecognised tool call shape"
        args = call["arguments"]
        if isinstance(args, str):
            try:
                args = _loads(args) if args.strip() else {}
            except json.JSONDecodeError as exc:
                return [], f"arguments are not valid JSON: {exc}"
        if not isinstance(args, dict):
            return [], "arguments must be a JSON object"
        calls.append({"name": call["name"], "arguments": args})

    if not calls:
        return [], "no tool call present"
    return calls, None
