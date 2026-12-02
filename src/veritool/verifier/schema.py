"""Schema normalisation.

BFCL and several public function-calling corpora use relaxed type names that JSON Schema
does not recognise: ``dict``, ``float``, ``list``, ``tuple``. Validating against them as-is
raises, and a validator that raises is worse than no validator: it silently turns a data
quality problem into a crash.

Everything is normalised to standard JSON Schema before validation.
"""

from __future__ import annotations

import copy
from typing import Any

TYPE_MAP = {
    "dict": "object",
    "object": "object",
    "float": "number",
    "double": "number",
    "list": "array",
    "tuple": "array",
    "array": "array",
    "int": "integer",
    "integer": "integer",
    "bool": "boolean",
    "boolean": "boolean",
    "str": "string",
    "string": "string",
    "number": "number",
}


def _map_type(value: str) -> str | None:
    """Map a (possibly messy) type string to a JSON Schema type.

    Public corpora contain values like `"str, optional"` or `"dict, optional"`. Passing those
    through makes jsonschema raise UnknownType, which crashes a whole evaluation run instead of
    reporting an invalid argument.
    """
    base = value.split(",")[0].strip().lower()
    return TYPE_MAP.get(base)


def normalize(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return copy.deepcopy(schema)

    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            mapped = _map_type(value)
            if mapped is not None:
                out[key] = mapped
            # an unmappable type is dropped: the field becomes unconstrained rather than fatal
        elif key == "type" and isinstance(value, list):
            mapped_list = [_map_type(v) for v in value if isinstance(v, str)]
            out[key] = [m for m in mapped_list if m is not None]
        elif key in ("properties", "patternProperties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {k: normalize(v) for k, v in value.items()}
        elif key in ("items", "additionalProperties", "not") and isinstance(value, (dict, list)):
            out[key] = normalize(value)
        elif key in ("anyOf", "oneOf", "allOf") and isinstance(value, list):
            out[key] = [normalize(v) for v in value]
        else:
            out[key] = copy.deepcopy(value)
    return out


def tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    """Accept both BFCL ``{"name","parameters"}`` and OpenAI ``{"function":{...}}``."""
    if "function" in tool:
        tool = tool["function"]
    params = tool.get("parameters") or tool.get("input_schema") or {"type": "object", "properties": {}}
    return normalize(params)
