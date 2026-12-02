"""Evaluate a model on held-out tool families.

    python -m veritool.eval.run_ood --model-path ... --adapter-path ... --limit 200

The report separates the three levels that matter: does the output parse, is the tool name
valid in the offered set, do the arguments match. Execution is not available for unseen tools,
so executable accuracy is reported only by the BFCL run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .model import LocalChatModel
from .ood import aggregate, load_ood, score_record

_ROOT = Path(__file__).resolve().parents[3]          # the repository
_CANDIDATES = [_ROOT / "data/processed/ood.jsonl", _ROOT.parent / "data/processed/ood.jsonl"]
DEFAULT_DATA = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])


def run(
    model: LocalChatModel,
    data_path: Path,
    limit: int | None,
    batch_size: int,
    out_path: Path | None,
    by_source: bool = True,
) -> dict[str, Any]:
    records = load_ood(data_path)
    if limit is not None:
        records = records[:limit]

    rows: list[dict[str, Any]] = []
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        prompts = [model.render_raw(r["messages"][0]["content"], r["tools"]) for r in chunk]
        outputs = model.generate(prompts)
        for record, output in zip(chunk, outputs):
            row = score_record(record, output)
            row["raw_output"] = output
            rows.append(row)

    result: dict[str, Any] = {
        "model": model.metadata(),
        "data": str(data_path),
        "started_at": started,
        "overall": aggregate(rows),
        "rows": rows,
    }
    if by_source:
        sources = sorted({r["source"] for r in rows})
        result["by_source"] = {s: aggregate([r for r in rows if r["source"] == s]) for s in sources}

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved -> {out_path}")
    print(json.dumps(result["overall"], indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/data/huyang/models/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    model = LocalChatModel(
        args.model_path,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        adapter_path=args.adapter_path,
    )
    run(model, args.data, args.limit, args.batch_size, args.out)


if __name__ == "__main__":
    main()
