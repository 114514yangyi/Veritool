"""Failure analysis over a saved BFCL run.

The model is **not** re-run. Raw generations are stored in the run file, so every failure can
be re-parsed and re-classified offline; the analysis also re-checks that the recomputed score
matches the stored one, which catches silent changes in the scorer.

    python -m veritool.eval.analyze --run runs/base_qwen3_4b_50.json --out docs/FAILURE_ANALYSIS.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..verifier import extract_calls
from .bfcl import FAILURE_KINDS, aggregate, load_cases, score_case

KIND_ORDER = ("ok",) + FAILURE_KINDS


def _load_run(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rescore(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Re-score every stored generation and verify the numbers have not drifted."""
    rows: list[dict[str, Any]] = []
    for category, payload in run["categories"].items():
        stored = {row["id"]: row for row in payload["rows"]}
        cases = {case.id: case for case in load_cases(category, limit=None)}
        for case_id, row in stored.items():
            case = cases.get(case_id)
            if case is None:
                continue
            calls, parse_error = extract_calls(row["raw_output"])
            scored = score_case(case, calls)
            scored["category"] = category
            scored["raw_output"] = row["raw_output"]
            scored["stored_call_correct"] = bool(row["call_correct"])
            scored["consistent"] = scored["call_correct"] == row["call_correct"]
            rows.append(scored)
    return rows


def matrix(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    for row in rows:
        for kind in row["failure_kinds"] or ["ok"]:
            table[row["category"]][kind] += 1
    return {category: dict(counter) for category, counter in table.items()}


def examples(rows: list[dict[str, Any]], kind: str, limit: int = 3) -> list[dict[str, Any]]:
    picked = [row for row in rows if row.get("failure_kind") == kind]
    picked.sort(key=lambda row: len(row.get("raw_output", "")))
    return picked[:limit]


def render(rows: list[dict[str, Any]], title: str = "BFCL failure analysis") -> str:
    total = len(rows)
    consistent = sum(row["consistent"] for row in rows)
    correct = sum(row["call_correct"] for row in rows)
    table = matrix(rows)
    categories = sorted(table)

    lines = [
        f"# {title}",
        "",
        f"{total} cases, {correct} correct ({correct / total:.3f}), "
        f"{consistent}/{total} re-scored consistently with the stored result.",
        "",
        "A case can be counted under more than one failure kind when it has several expected "
        "calls: a parallel request can be half right.",
        "",
        "## Failure kinds by category",
        "",
        "| category | " + " | ".join(KIND_ORDER) + " |",
        "|---" * (len(KIND_ORDER) + 1) + "|",
    ]
    for category in categories:
        counts = table[category]
        lines.append(
            f"| {category} | " + " | ".join(str(counts.get(kind, 0)) for kind in KIND_ORDER) + " |"
        )

    totals = Counter()
    for counts in table.values():
        totals.update(counts)
    failing = [(kind, count) for kind, count in totals.items() if kind != "ok"]
    failing.sort(key=lambda item: -item[1])

    lines += ["", "## Where the errors are", ""]
    if not failing:
        lines.append("No failures.")
    else:
        for kind, count in failing:
            share = count / sum(totals.values())
            lines.append(f"- **{kind}** — {count} cases ({share:.1%} of all classified outcomes)")
    lines.append("")

    for kind, _ in failing:
        picked = examples(rows, kind)
        if not picked:
            continue
        lines += [f"### Examples: {kind}", ""]
        for row in picked:
            lines.append(f"**{row['id']}** ({row['category']})")
            lines.append("")
            lines.append(f"- model output: `{_short(row['raw_output'])}`")
            for problem in row.get("problems", [])[:2]:
                lines.append(f"- problem: `{problem}`")
            lines.append("")

    lines += [
        "## Method",
        "",
        "- Generations are read from the run file; the model is never re-run.",
        "- Each case is re-scored with the current scorer, and the result is compared with the "
        "stored one. A mismatch would mean the scoring logic changed after the run and the "
        "comparison is no longer apples-to-apples.",
        "- `wrong_tool` counts cases where the expected tool was never called at all, so a "
        "near-miss on arguments is not hidden inside it.",
        "",
    ]
    return "\n".join(lines)


def _short(text: str, limit: int = 240) -> str:
    text = " ".join(str(text).split()).replace("`", "'")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def rewrite_run(run_path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Re-apply recomputed verdicts to the stored run.

    Only the verdict fields change; raw generations are untouched. The revision marker makes
    it obvious that the scores in this file came from a later scorer than the one that
    produced it — silently keeping stale verdicts would be worse than either option.
    """
    run = _load_run(run_path)
    by_id = {row["id"]: row for row in rows}
    for category, payload in run["categories"].items():
        rescored = []
        for row in payload["rows"]:
            new = by_id.get(row["id"])
            if new is None:
                continue
            for key in ("call_correct", "strict_correct", "parsed", "n_calls", "failure_kind", "failure_kinds", "problems"):
                row[key] = new[key]
            row["consistent"] = True
            rescored.append(row)
        payload["rows"] = rescored
        payload["summary"] = aggregate(rescored)
    run["overall"] = aggregate([row for payload in run["categories"].values() for row in payload["rows"]])
    run["scorer_revision"] = "bfcl-standardized-strings"
    Path(run_path).write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    return run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="BFCL failure analysis")
    parser.add_argument("--rewrite", action="store_true", help="apply recomputed verdicts to the run file")
    args = parser.parse_args()

    run = _load_run(args.run)
    rows = rescore(run)
    if args.rewrite:
        rewrite_run(args.run, rows)
    report = render(rows, title=args.title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")

    summary = aggregate(rows)
    print(json.dumps({"rescored": len(rows), "consistent": sum(r["consistent"] for r in rows), **summary}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
