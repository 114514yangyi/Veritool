"""BFCL v4 adapter: loading, prompt rendering and answer matching.

Two deliberate choices:

* **Ground truth is the acceptable-value list, not a single golden string.** BFCL lists every
  accepted spelling per argument, so `["units", ""]` means both are correct. Comparing against
  one canonical answer produces false negatives on perfectly valid calls.
* **Irrelevance cases have no answer file.** The expected behaviour is *no tool call*, which is
  why the loader returns `ground_truth=None` rather than an empty list and the scorer treats the
  two cases differently.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

DEFAULT_DATA_DIR = Path(
    os.environ.get("BFCL_DATA_DIR", "")) if os.environ.get("BFCL_DATA_DIR") else None


def _resolve_data_dir(data_dir: Path | str | None) -> Path:
    """Locate the pinned BFCL data, whether it sits inside the repo or beside it."""
    if data_dir is not None:
        return Path(data_dir)
    if DEFAULT_DATA_DIR is not None:
        return DEFAULT_DATA_DIR
    here = Path(__file__).resolve()
    for base in here.parents:
        candidate = base / "third_party/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "BFCL data not found; run scripts/fetch_third_party.sh or set BFCL_DATA_DIR"
    )

# Categories with a usable ground-truth file, and whether a call is expected.
SINGLE_TURN_CATEGORIES = {
    "simple_python": True,
    "multiple": True,
    "parallel": True,
    "irrelevance": False,
}


@dataclass
class Case:
    id: str
    user_message: str
    tools: list[dict[str, Any]]
    ground_truth: list[dict[str, Any]] | None
    category: str
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def expects_call(self) -> bool:
        return self.ground_truth is not None


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_cases(
    category: str,
    limit: int | None = None,
    offset: int = 0,
    data_dir: Path | str | None = None,
) -> list[Case]:
    data_dir = _resolve_data_dir(data_dir)
    questions = data_dir / f"BFCL_v4_{category}.json"
    if not questions.exists():
        raise FileNotFoundError(f"no questions at {questions}")
    answers = data_dir / "possible_answer" / f"BFCL_v4_{category}.json"

    gt_by_id: dict[str, list[dict[str, Any]]] = {}
    if answers.exists():
        for row in _iter_jsonl(answers):
            gt_by_id[row["id"]] = row["ground_truth"]

    cases: list[Case] = []
    for row in _iter_jsonl(questions):
        turns = row["question"][0]
        user_message = "\n".join(t["content"] for t in turns if t.get("role") == "user")
        cases.append(
            Case(
                id=row["id"],
                user_message=user_message,
                tools=row.get("function", []),
                ground_truth=gt_by_id.get(row["id"]) if row["id"] in gt_by_id else None,
                category=category,
                raw=row,
            )
        )
    cases = cases[offset:]
    if limit is not None:
        cases = cases[:limit]
    return cases


# ------------------------------------------------------------------------------- matching


_STRIP = re.compile(r"[ \,\.\/\-\_\*\^]")


def _standardize_string(text: str) -> str:
    """BFCL's `standardize_string`: drop spaces and `,./-_*^`, lowercase, unify quotes."""
    return _STRIP.sub("", text).lower().replace("'", '"')


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def values_match(actual: Any, acceptable: list[Any]) -> bool:
    """True when `actual` is one of the accepted spellings.

    String comparison follows BFCL's own rule: spaces and `,./-_*^` are stripped and case is
    ignored before comparing, so `3x^2 + 2x` matches `3x**2 + 2x`. Without this the scorer is
    stricter than the benchmark it claims to measure and every math answer looks wrong.
    """
    for candidate in acceptable:
        if candidate == "" and actual in ("", None):
            return True
        if isinstance(actual, str) and isinstance(candidate, str):
            if _standardize_string(actual) == _standardize_string(candidate):
                return True
            continue
        num_a, num_b = _as_number(actual), _as_number(candidate)
        if num_a is not None and num_b is not None and abs(num_a - num_b) < 1e-6:
            return True
        if actual == candidate:
            return True
        if isinstance(actual, list) and isinstance(candidate, list):
            if len(actual) == len(candidate) and all(values_match(a, [c]) for a, c in zip(actual, candidate)):
                return True
    return False


FAILURE_KINDS = (
    "no_call",
    "spurious_call",
    "wrong_tool",
    "missing_argument",
    "wrong_value",
    "extra_arguments",
    "partial",
)


@dataclass
class CallComparison:
    matched: bool
    strict: bool
    kinds: list[str]
    messages: list[str]


def compare_call(call: dict[str, Any], expected: dict[str, dict[str, list[Any]]]) -> CallComparison:
    """Compare one call to one expected function entry, with structured failure reasons.

    `matched` tolerates extra arguments (they are a cleanliness problem, not a wrong answer);
    `strict` does not. Keeping the two apart is what lets the report separate "answered the
    wrong thing" from "answered the right thing with junk attached".
    """
    name = call.get("name", "")
    if name not in expected:
        return CallComparison(False, False, ["wrong_tool"], [f"expected {sorted(expected)} got {name!r}"])

    accepted = expected[name]
    args = call.get("arguments") or {}
    kinds: list[str] = []
    messages: list[str] = []

    for param, acceptable in accepted.items():
        # BFCL's convention: an empty string in the acceptable list means the argument may
        # be omitted entirely.
        optional = any(v == "" for v in acceptable)
        if param not in args:
            if not optional:
                kinds.append("missing_argument")
                messages.append(f"missing {param}")
        elif not values_match(args[param], list(acceptable)):
            kinds.append("wrong_value")
            messages.append(f"{param}={args[param]!r} not in {acceptable}")

    extra = [key for key in args if key not in accepted]
    if extra:
        kinds.append("extra_arguments")
        messages.append(f"extra {extra}")

    hard = {"wrong_tool", "missing_argument", "wrong_value"}
    matched = not (set(kinds) & hard)
    return CallComparison(matched, matched and not kinds, kinds, messages)


def match_one_call(call: dict[str, Any], expected: dict[str, dict[str, list[Any]]]) -> tuple[bool, bool, list[str]]:
    """Return (matched, strict, problems) for one expected function entry."""
    comparison = compare_call(call, expected)
    return comparison.matched, comparison.strict, comparison.messages


def _worst_kind(kinds: list[str]) -> str:
    for kind in FAILURE_KINDS:
        if kind in kinds:
            return kind
    return "ok"


def score_case(case: Case, calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Score one episode. `calls` is whatever the parser recovered from the model output."""
    if not case.expects_call:
        correct = len(calls) == 0
        return {
            "id": case.id,
            "expects_call": False,
            "parsed": True,
            "n_calls": len(calls),
            "call_correct": correct,
            "strict_correct": correct,
            "failure_kind": "ok" if correct else "spurious_call",
            "failure_kinds": [] if correct else ["spurious_call"],
            "problems": [] if correct else [f"called {[c.get('name') for c in calls]} when no tool applies"],
        }

    if not calls:
        return {
            "id": case.id,
            "expects_call": True,
            "parsed": False,
            "n_calls": 0,
            "call_correct": False,
            "strict_correct": False,
            "failure_kind": "no_call",
            "failure_kinds": ["no_call"],
            "problems": ["no tool call produced"],
        }

    expected_list: list[dict[str, dict[str, list[Any]]]] = case.ground_truth or []
    used: set[int] = set()
    problems: list[str] = []
    kinds: list[str] = []
    matched_count = 0
    strict_all = True

    for expected in expected_list:
        best: tuple[int, CallComparison] | None = None
        closest: CallComparison | None = None
        closest_penalty = 10**6
        for idx, call in enumerate(calls):
            if idx in used:
                continue
            comparison = compare_call(call, expected)
            if comparison.matched:
                best = (idx, comparison)
                break
            if len(comparison.messages) < closest_penalty:
                closest_penalty = len(comparison.messages)
                closest = comparison
        if best is None:
            if closest is not None:
                kinds.extend(closest.kinds)
                problems.append(f"no call matched {list(expected)}; closest attempt: {closest.messages}")
            else:
                # No unused call is left for this expected entry: the case is partial, not a
                # total failure to call, and labelling it "no_call" would hide that.
                problems.append(f"no call left for {list(expected)}")
            continue
        used.add(best[0])
        matched_count += 1
        kinds.extend(best[1].kinds)
        if not best[1].strict:
            strict_all = False

    matched_all = matched_count == len(expected_list)
    if not matched_all and matched_count > 0:
        kinds.append("partial")
    if matched_all and not strict_all and not kinds:
        kinds.append("extra_arguments")

    return {
        "id": case.id,
        "expects_call": True,
        "parsed": True,
        "n_calls": len(calls),
        "call_correct": matched_all,
        "strict_correct": matched_all and strict_all,
        "failure_kind": "ok" if matched_all and strict_all else _worst_kind(kinds),
        "failure_kinds": sorted(set(kinds)),
        "problems": problems,
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    n = len(rows)
    expects = [r for r in rows if r["expects_call"]]
    return {
        "n": n,
        "expects_call_n": len(expects),
        "parse_rate": sum(r["parsed"] for r in rows) / n,
        "call_correct": sum(r["call_correct"] for r in rows) / n,
        "strict_correct": sum(r["strict_correct"] for r in rows) / n,
        "avg_calls": sum(r["n_calls"] for r in rows) / n,
        "abstain_rate_on_irrelevance": (
            sum(r["call_correct"] for r in rows if not r["expects_call"]) / (n - len(expects))
            if n - len(expects)
            else float("nan")
        ),
    }
