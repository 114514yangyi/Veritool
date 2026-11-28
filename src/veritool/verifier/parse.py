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


def _balanced_end(text: str, start: int) -> int | None:
    """Index just past the bracket that closes text[start], or None if unbalanced."""
    opener = text[start]
    closer = {"{": "}", "[": "]"}[opener]
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _all_json_blocks(text: str) -> list[Any]:
    blocks: list[Any] = []
    i = 0
    while i < len(text):
        if text[i] in "[{":
            end = _balanced_end(text, i)
            if end is not None:
                try:
                    blocks.append(json.loads(text[i:end]))
                    i = end
                    continue
                except json.JSONDecodeError:
                    pass
        i += 1
    return blocks


def _first_json_block(text: str) -> Any:
    for candidate in _FENCE.findall(text):
        try:
            return _loads(candidate.strip())
        except json.JSONDecodeError:
            continue
    blocks = _all_json_blocks(text)
    return blocks[0] if blocks else None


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
    """Return (calls, parse_error). Calls are guaranteed to be a list of dicts.

    A response may contain several ``<tool_call>`` blocks (parallel calling) or a JSON array.
    Every block is parsed, not just the first one — counting only the first silently turns a
    correct parallel answer into a failure.
    """
    if isinstance(payload, str):
        text = payload.strip()
        parsed: Any = None
        try:
            parsed = _loads(text)
        except json.JSONDecodeError:
            parsed = None
        if parsed is None:
            blocks = [b for b in _all_json_blocks(text) if isinstance(b, (dict, list))]
            if not blocks:
                fenced = _first_json_block(text)
                if fenced is None:
                    return [], "no JSON object found in the response"
                blocks = [fenced]
            parsed = blocks if len(blocks) > 1 else blocks[0]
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
