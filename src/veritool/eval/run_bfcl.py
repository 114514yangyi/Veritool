"""Run BFCL v4 single-turn categories against a local model.

    CUDA_VISIBLE_DEVICES=7 python -m veritool.eval.run_bfcl \
        --category simple_python --limit 50 --out runs/base_simple_python.json

The output keeps per-case raw generations, parsed calls and scores, so a failure analysis
never needs to re-run the model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from ..verifier import extract_calls
from .bfcl import SINGLE_TURN_CATEGORIES, aggregate, load_cases, score_case
from .model import LocalChatModel


def run(
    model: LocalChatModel,
    categories: list[str],
    limit: int | None,
    batch_size: int,
    out_path: Path | None,
    offset: int = 0,
) -> dict[str, Any]:
    results: dict[str, Any] = {"model": model.metadata(), "categories": {}, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    all_rows: list[dict[str, Any]] = []

    for category in categories:
        cases = load_cases(category, limit=limit, offset=offset)
        prompts = [model.render(case) for case in cases]
        rows: list[dict[str, Any]] = []
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            outputs = model.generate(chunk)
            for case, output in zip(cases[start:start + batch_size], outputs):
                calls, parse_error = extract_calls(output)
                row = score_case(case, calls)
                row.update(
                    {
                        "category": category,
                        "raw_output": output,
                        "parse_error": parse_error,
                        "calls": calls,
                        "user_message": case.user_message,
                    }
                )
                rows.append(row)
        results["categories"][category] = {"summary": aggregate(rows), "rows": rows}
        all_rows.extend(rows)
        print(f"[{category}] " + json.dumps(results["categories"][category]["summary"]))

    results["overall"] = aggregate(all_rows)
    results["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved -> {out_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/data/huyang/models/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--category", default="simple_python", choices=sorted(SINGLE_TURN_CATEGORIES) + ["all"])
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    categories = sorted(SINGLE_TURN_CATEGORIES) if args.category == "all" else [args.category]
    model = LocalChatModel(
        args.model_path, device=args.device, max_new_tokens=args.max_new_tokens, adapter_path=args.adapter_path
    )
    run(model, categories, args.limit, args.batch_size, args.out, args.offset)


if __name__ == "__main__":
    main()
