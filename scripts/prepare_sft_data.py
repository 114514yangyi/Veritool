#!/usr/bin/env python
"""Build the two SFT arms from the processed corpus.

    python scripts/prepare_sft_data.py --processed ../data/processed --out ../data/sft

Arms are matched on **total examples and steps**, not on distinct source tasks:

* `clean`  — 3,000 original records, no augmentation;
* `robust` — 3,000 records, of which 1,000 are augmented variants (2:1 mix).

The robust arm therefore sees fewer distinct originals. That is inherent to augmentation and
is stated in the report rather than hidden by a different step count.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CLEAN_SIZE = 3000
ROBUST_ORIGINALS = 2000
ROBUST_AUGMENTED = 1000

DATASET_INFO = {
    "sft_train": {
        "file_name": "train.json",
        "formatting": "sharegpt",
        "columns": {"messages": "conversations", "tools": "tools"},
    }
}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def to_sharegpt(record: dict) -> dict:
    conversations = [{"from": "human", "value": record["messages"][0]["content"]}]
    assistant = record["messages"][1]
    if record["target"] == "call":
        for call in assistant["tool_calls"]:
            conversations.append({"from": "function_call", "value": json.dumps(call, ensure_ascii=False)})
    else:
        conversations.append({"from": "gpt", "value": assistant["content"]})
    return {
        "id": record["id"],
        "conversations": conversations,
        "tools": json.dumps(record["tools"], ensure_ascii=False),
    }


def write_arm(out: Path, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps(DATASET_INFO, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = load(args.processed / "train.jsonl")
    originals = [r for r in rows if not r["meta"].get("augment")]
    augmented = [r for r in rows if r["meta"].get("augment")]
    print(f"pool: originals={len(originals)} augmented={len(augmented)}")

    rng = random.Random(args.seed)
    rng.shuffle(originals)
    rng.shuffle(augmented)

    clean = [to_sharegpt(r) for r in originals[:CLEAN_SIZE]]
    robust_mix = originals[:ROBUST_ORIGINALS] + augmented[:ROBUST_AUGMENTED]
    rng.shuffle(robust_mix)
    robust = [to_sharegpt(r) for r in robust_mix]

    write_arm(args.out / "clean", clean)
    write_arm(args.out / "robust", robust)

    for name, arm in (("clean", clean), ("robust", robust)):
        print(f"{name}: {len(arm)} examples")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
