"""Compare several OOD runs.

    python -m veritool.eval.compare_ood --run base=runs/ood_base.json \
        --run clean=runs/ood_clean.json --run robust=runs/ood_robust.json

Kept separate from the BFCL comparison because the two measure different things: BFCL has an
executor, OOD does not, so OOD stops at parse / name / schema / arguments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

COLUMNS = ("correct", "argument_match_rate", "schema_valid_rate", "name_accuracy", "parse_rate", "abstain_rate")
HEADERS = ("correct", "args match", "schema", "name", "parse", "abstain")


def load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def render(runs: dict[str, dict[str, Any]], title: str = "OOD (unseen tool families)") -> str:
    names = list(runs)
    lines = [f"## {title}", "", "| run | " + " | ".join(HEADERS) + " |", "|---" + "|---:" * len(HEADERS) + "|"]
    for name in names:
        overall = runs[name]["overall"]
        cells = [f"{overall[column]:.3f}" if isinstance(overall.get(column), float) else "—" for column in COLUMNS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    reference = names[0]
    lines += ["", f"Δ vs `{reference}`", ""]
    lines.append("| run | correct | args match |")
    lines.append("|---|---:|---:|")
    for name in names:
        delta_correct = runs[name]["overall"]["correct"] - runs[reference]["overall"]["correct"]
        delta_args = runs[name]["overall"]["argument_match_rate"] - runs[reference]["overall"]["argument_match_rate"]
        lines.append(f"| {name} | {delta_correct:+.3f} | {delta_args:+.3f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="name=path, first is the reference")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    runs: dict[str, dict[str, Any]] = {}
    for item in args.run:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected name=path, got {item!r}")
        runs[name] = load(Path(path))

    text = render(runs)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
