#!/usr/bin/env python
"""Build the two SFT arms from the processed corpus.

    python scripts/prepare_sft_data.py --processed ../data/processed --out ../data/sft

Arms are matched on **total examples and steps**, not on distinct source tasks:

* `clean`  — 3,000 original records, no augmentation;
* `robust` — 3,000 records, of which 1,000 are augmented variants (2:1 mix).

**Composition is controlled, not left to chance.** The source corpus is 55 % abstention
examples ("do not call a tool"), and sampling it uniformly taught the model to answer instead
of calling: the first clean arm dropped BFCL simple_python from 1.00 to 0.80 and parallel from
0.88 to 0.44, with average calls falling to 0.82. The quotas below keep abstention as a
minority signal.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

CLEAN_SIZE = 3000
ROBUST_ORIGINALS = 2000
ROBUST_AUGMENTED = 1000

# Share of the *original* portion, by target type.
QUOTAS = {"call": 0.70, "abstain": 0.20, "text": 0.10}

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
        # All calls go in ONE assistant turn, as consecutive <tool_call> blocks. Emitting one
        # `function_call` turn per call taught the model "one call per turn": BFCL parallel
        # fell from 0.88 to 0.06 because it never emitted two calls in a single message.
        blocks = [
            f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>"
            for call in assistant["tool_calls"]
        ]
        conversations.append({"from": "gpt", "value": "\n".join(blocks)})
    else:
        conversations.append({"from": "gpt", "value": assistant["content"]})
    return {
        "id": record["id"],
        "conversations": conversations,
        "tools": json.dumps(record["tools"], ensure_ascii=False),
    }


def sample_by_target(pool: list[dict], total: int, rng: random.Random) -> tuple[list[dict], Counter]:
    """Take `total` records with the target mix defined by QUOTAS, filling shortfalls."""
    by_target: dict[str, list[dict]] = defaultdict(list)
    for record in pool:
        by_target[record["target"]].append(record)
    for rows in by_target.values():
        rng.shuffle(rows)

    picked: list[dict] = []
    for target, share in QUOTAS.items():
        want = int(total * share)
        rows = by_target.get(target, [])
        picked.extend(rows[:want])
        by_target[target] = rows[want:]

    # Fill any shortfall (a target with fewer rows than its quota) from what is left,
    # call examples first, so the mix never silently drifts towards abstention.
    shortfall = total - len(picked)
    for target in ("call", "text", "abstain"):
        if shortfall <= 0:
            break
        take = by_target.get(target, [])[:shortfall]
        picked.extend(take)
        shortfall -= len(take)

    rng.shuffle(picked)
    return picked, Counter(record["target"] for record in picked)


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

    clean_picked, clean_mix = sample_by_target(originals, CLEAN_SIZE, rng)
    clean = [to_sharegpt(r) for r in clean_picked]
    write_arm(args.out / "clean", clean)

    robust_originals, robust_mix = sample_by_target(originals, ROBUST_ORIGINALS, rng)
    rng.shuffle(augmented)
    robust_mix_rows = robust_originals + augmented[:ROBUST_AUGMENTED]
    rng.shuffle(robust_mix_rows)
    robust = [to_sharegpt(r) for r in robust_mix_rows]
    write_arm(args.out / "robust", robust)

    aug_mix = Counter(r["target"] for r in augmented[:ROBUST_AUGMENTED])
    print(f"clean : {len(clean)} examples  mix={dict(clean_mix)}")
    print(f"robust: {len(robust)} examples  originals={dict(robust_mix)} augmented={dict(aug_mix)}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
