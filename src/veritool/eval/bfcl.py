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
    """True when `actual` is one of the accepted spellings."""
    for candidate in acceptable:
        if candidate == "" and actual in ("", None):
            return True
        if isinstance(actual, str) and isinstance(candidate, str):
            if actual.strip().lower() == candidate.strip().lower():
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


def match_one_call(call: dict[str, Any], expected: dict[str, dict[str, list[Any]]]) -> tuple[bool, bool, list[str]]:
    """Return (matched, strict, problems) for one expected function entry."""
    name = call.get("name", "")
    if name not in expected:
        return False, False, [f"expected {sorted(expected)} got {name!r}"]
    accepted = expected[name]
    args = call.get("arguments") or {}
    problems: list[str] = []
    for param, acceptable in accepted.items():
        # BFCL's convention: an empty string in the acceptable list means the argument may
        # be omitted entirely.
        optional = any(v == "" for v in acceptable)
        if param not in args:
            if not optional:
                problems.append(f"missing {param}")
        elif not values_match(args[param], list(acceptable)):
            problems.append(f"{param}={args[param]!r} not in {acceptable}")
    extra = [k for k in args if k not in accepted]
    return (not problems), (not problems and not extra), problems + ([f"extra {extra}"] if extra else [])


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
            "problems": ["no tool call produced"],
        }

    expected_list: list[dict[str, dict[str, list[Any]]]] = case.ground_truth or []
    used: set[int] = set()
    problems: list[str] = []
    matched_all = True
    strict_all = True

    for expected in expected_list:
        best: tuple[int, bool, bool, list[str]] | None = None
        worst_issues: list[str] = []
        worst_penalty = 10**6
        for idx, call in enumerate(calls):
            if idx in used:
                continue
            matched, strict, issues = match_one_call(call, expected)
            if matched:
                best = (idx, matched, strict, issues)
                break
            if len(issues) < worst_penalty:
                worst_penalty = len(issues)
                worst_issues = issues
        if best is None:
            matched_all = False
            strict_all = False
            problems.append(
                f"no call matched {list(expected)}; closest attempt: {worst_issues}"
            )
            continue
        used.add(best[0])
        if not best[2]:
            strict_all = False

    return {
        "id": case.id,
        "expects_call": True,
        "parsed": True,
        "n_calls": len(calls),
        "call_correct": matched_all,
        "strict_correct": strict_all,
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
