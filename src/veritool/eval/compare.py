"""Compare several BFCL runs in one table.

    python -m veritool.eval.compare \
        --run base=runs/base_qwen3_4b_50.json \
        --run clean=runs/sft_clean.json \
        --run robust=runs/sft_robust.json \
        --out docs/RESULTS.md

The first run is the reference: every delta is against it. Deltas are reported per category
because a fine-tune that lifts `multiple` while breaking `irrelevance` should not look like a
uniform win.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

CATEGORY_ORDER = ("simple_python", "multiple", "parallel", "irrelevance")


def load_run(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _summary(run: dict[str, Any], category: str) -> dict[str, Any] | None:
    payload = run.get("categories", {}).get(category)
    return payload.get("summary") if payload else None


def comparison(runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    names = list(runs)
    reference = names[0]
    rows: list[dict[str, Any]] = []
    for category in CATEGORY_ORDER:
        row: dict[str, Any] = {"category": category}
        base_value = None
        for name in names:
            summary = _summary(runs[name], category)
            if summary is None:
                continue
            row[name] = summary["call_correct"]
            row[f"{name}_calls"] = summary["avg_calls"]
            if name == reference:
                base_value = summary["call_correct"]
        if base_value is not None:
            for name in names:
                if name in row:
                    row[f"{name}_delta"] = row[name] - base_value
        rows.append(row)
    return rows


def overall(runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    reference = next(iter(runs))
    base = runs[reference].get("overall", {}).get("call_correct")
    for name, run in runs.items():
        summary = run.get("overall", {})
        rows.append(
            {
                "model": name,
                "cases": summary.get("n", 0),
                "parse_rate": summary.get("parse_rate", float("nan")),
                "call_correct": summary.get("call_correct", float("nan")),
                "delta_vs_reference": (summary.get("call_correct", float("nan")) - base) if base is not None else float("nan"),
                "avg_calls": summary.get("avg_calls", float("nan")),
                "abstain_on_irrelevance": summary.get("abstain_rate_on_irrelevance", float("nan")),
            }
        )
    return rows


def _fmt(value: Any, spec: str = "{:.3f}") -> str:
    if isinstance(value, float):
        return "—" if value != value else spec.format(value)
    return str(value)


def render(runs: dict[str, dict[str, Any]], title: str = "Results") -> str:
    names = list(runs)
    reference = names[0]
    lines = [f"# {title}", ""]

    lines += ["## Overall", "", "| model | cases | parse | call correct | Δ vs " + reference + " | avg calls | abstain (irrelevance) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in overall(runs):
        lines.append(
            f"| {row['model']} | {row['cases']} | {_fmt(row['parse_rate'])} | {_fmt(row['call_correct'])} "
            f"| {_fmt(row['delta_vs_reference'], '{:+.3f}')} | {_fmt(row['avg_calls'], '{:.2f}')} "
            f"| {_fmt(row['abstain_on_irrelevance'])} |"
        )

    lines += ["", "## By category", "", "| category | " + " | ".join(names) + " | " + " | ".join(f"Δ {n}" for n in names[1:]) + " |"]
    lines.append("|---" + "|---:" * len(names) + "|---:" * (len(names) - 1) + "|")
    for row in comparison(runs):
        cells = [_fmt(row.get(name)) for name in names]
        deltas = [_fmt(row.get(f"{name}_delta"), "{:+.3f}") for name in names[1:]]
        lines.append(f"| {row['category']} | " + " | ".join(cells + deltas) + " |")

    lines += [
        "",
        "## Reading this table",
        "",
        f"- `{reference}` is the reference; deltas are absolute percentage points.",
        "- A lift on `multiple`/`parallel` with a drop on `irrelevance` means the model learned to "
        "call more, not to call better. Both directions are reported.",
        "- `avg_calls` is the cheapest proxy for verbosity: a model that scores the same with more "
        "calls is buying accuracy with tokens, and the cost shows up here.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="name=path, repeatable; first is the reference")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default="Results")
    args = parser.parse_args()

    runs: dict[str, dict[str, Any]] = {}
    for item in args.run:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected name=path, got {item!r}")
        runs[name] = load_run(Path(path))

    text = render(runs, title=args.title)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
