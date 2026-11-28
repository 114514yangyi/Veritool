"""The four-level verifier.

A single 0/1 is not enough. "The model asked for a tool that does not exist" and "the tool
ran but the argument was a string instead of an integer" need different fixes, and only one
of them is a formatting problem. The verdict therefore keeps every level separate and names
the first level that failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import jsonschema

from .parse import extract_calls
from .schema import tool_schema

Executor = Callable[[str, dict[str, Any]], Mapping[str, Any]]

ERROR_TYPES = (
    "ok",
    "parse_error",
    "unknown_tool",
    "missing_required_argument",
    "type_mismatch",
    "enum_mismatch",
    "invalid_arguments",
    "execution_error",
)


@dataclass
class Verdict:
    parsed: bool
    tool_name_ok: bool
    schema_ok: bool
    execution_ok: bool | None
    error_type: str
    message: str = ""
    missing: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    tool: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    executed: dict[str, Any] | None = None

    @property
    def score(self) -> int:
        return int(self.parsed) + int(self.tool_name_ok) + int(self.schema_ok) + int(bool(self.execution_ok))

    @property
    def max_score(self) -> int:
        return 3 if self.execution_ok is None else 4

    @property
    def recoverable(self) -> bool:
        return self.error_type in {
            "missing_required_argument", "type_mismatch", "enum_mismatch", "invalid_arguments", "execution_error"
        }

    def identity(self, tool: str) -> "Verdict":
        self.tool = tool
        return self

    def as_dict(self) -> dict[str, Any]:
        return {
            "parsed": self.parsed,
            "tool_name_ok": self.tool_name_ok,
            "schema_ok": self.schema_ok,
            "execution_ok": self.execution_ok,
            "error_type": self.error_type,
            "message": self.message,
            "missing": list(self.missing),
            "invalid": list(self.invalid),
            "tool": self.tool,
            "arguments": self.arguments,
            "score": self.score,
            "max_score": self.max_score,
            "recoverable": self.recoverable,
        }


def _tool_index(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for tool in tools:
        raw = tool.get("function", tool)
        name = raw.get("name")
        if name:
            index[name] = raw
    return index


def _classify(error: jsonschema.ValidationError) -> str:
    if error.validator == "required":
        return "missing_required_argument"
    if error.validator == "type":
        return "type_mismatch"
    if error.validator == "enum":
        return "enum_mismatch"
    return "invalid_arguments"


def verify_call(call: dict[str, Any], tools: list[dict[str, Any]], executor: Executor | None = None) -> Verdict:
    index = _tool_index(tools)
    name = call.get("name", "")
    args = call.get("arguments") or {}

    if name not in index:
        return Verdict(
            parsed=True, tool_name_ok=False, schema_ok=False, execution_ok=None,
            error_type="unknown_tool", message=f"no tool named {name!r}", tool=name, arguments=args,
        )

    schema = tool_schema(index[name])
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(args), key=lambda e: list(e.absolute_path))

    if errors:
        missing: list[str] = []
        invalid: list[str] = []
        first = errors[0]
        for error in errors:
            path = "/".join(str(p) for p in error.absolute_path) or "<root>"
            invalid.append(f"{path}: {error.message}")
            if error.validator == "required":
                # jsonschema puts the field name in the message, not in the path
                for fieldname in schema.get("required", []):
                    if fieldname in error.message and fieldname not in args:
                        missing.append(fieldname)
        return Verdict(
            parsed=True, tool_name_ok=True, schema_ok=False, execution_ok=None,
            error_type=_classify(first), message=first.message,
            missing=sorted(set(missing)), invalid=invalid, tool=name, arguments=args,
        )

    if executor is None:
        return Verdict(
            parsed=True, tool_name_ok=True, schema_ok=True, execution_ok=None,
            error_type="ok", tool=name, arguments=args,
        )

    try:
        result = dict(executor(name, args))
    except Exception as exc:  # noqa: BLE001 - execution is adversarial by nature
        return Verdict(
            parsed=True, tool_name_ok=True, schema_ok=True, execution_ok=False,
            error_type="execution_error", message=f"{type(exc).__name__}: {exc}",
            tool=name, arguments=args,
        )

    ok = bool(result.get("ok", False))
    return Verdict(
        parsed=True, tool_name_ok=True, schema_ok=True, execution_ok=ok,
        error_type="ok" if ok else "execution_error",
        message=str(result.get("error", "")), tool=name, arguments=args, executed=result,
    )


def verify(output: Any, tools: list[dict[str, Any]], executor: Executor | None = None) -> Verdict:
    calls, parse_error = extract_calls(output)
    if parse_error is not None or not calls:
        return Verdict(
            parsed=False, tool_name_ok=False, schema_ok=False, execution_ok=None,
            error_type="parse_error", message=parse_error or "no tool call present",
        )
    return verify_call(calls[0], tools, executor)


def verify_all(output: Any, tools: list[dict[str, Any]], executor: Executor | None = None) -> list[Verdict]:
    calls, parse_error = extract_calls(output)
    if parse_error is not None or not calls:
        return [
            Verdict(
                parsed=False, tool_name_ok=False, schema_ok=False, execution_ok=None,
                error_type="parse_error", message=parse_error or "no tool call present",
            )
        ]
    return [verify_call(call, tools, executor) for call in calls]
