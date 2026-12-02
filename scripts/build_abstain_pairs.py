#!/usr/bin/env python
"""Add abstention preferences to a DPO set.

The first DPO run used only call-versus-call pairs. Every chosen answer was a tool call, so the
policy learned "always call": BFCL irrelevance fell 0.96 -> 0.76 and the abstention rate on the
OOD set fell 0.318 -> 0.045. A preference set that never prefers *not calling* teaches the
opposite of what the evaluation rewards.

This script takes the records whose correct target is an answer (no call) and pairs that answer
against a plausible call taken from another record:

    chosen   = the reference answer / refusal
    rejected = a call that should not have been made

    python scripts/build_abstain_pairs.py --sft ../data/sft/robust/train.json \
        --call-pairs ../data/dpo/train.json --out ../data/dpo_mixed --abstain 400
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DATASET_INFO = {
    "dpo_train": {
        "file_name": "train.json",
        "formatting": "sharegpt",
        "ranking": True,
        "columns": {
            "messages": "conversations",
            "chosen": "chosen",
            "rejected": "rejected",
            "tools": "tools",
        },
    }
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft", type=Path, required=True, help="sharegpt SFT data")
    parser.add_argument("--call-pairs", type=Path, required=True, help="pairs built from call targets")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--abstain", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train = json.loads(Path(args.sft).read_text(encoding="utf-8"))
    call_pairs = json.loads(Path(args.call_pairs).read_text(encoding="utf-8"))

    answers: list[tuple[str, str, str]] = []
    calls: list[str] = []
    for row in train:
        turns = row["conversations"]
        outputs = [turn["value"] for turn in turns if turn.get("from") == "gpt"]
        if not outputs:
            continue
        value = outputs[-1]
        if "<tool_call>" in value:
            calls.append(value)
        else:
            answers.append((turns[0]["value"], value, row["tools"]))

    rng = random.Random(args.seed)
    rng.shuffle(answers)
    if not calls:
        raise SystemExit("no call examples found; cannot build rejected samples")

    abstain = [
        {
            "conversations": [{"from": "human", "value": prompt}],
            "chosen": {"from": "gpt", "value": answer},
            "rejected": {"from": "gpt", "value": rng.choice(calls)},
            "tools": tools,
            "scores": {"chosen": 1, "rejected": -1, "kind": "abstain"},
        }
        for prompt, answer, tools in answers[: args.abstain]
    ]

    mixed = call_pairs + abstain
    rng.shuffle(mixed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train.json").write_text(json.dumps(mixed, ensure_ascii=False), encoding="utf-8")
    (args.out / "dataset_info.json").write_text(json.dumps(DATASET_INFO, indent=2), encoding="utf-8")
    print(f"call pairs {len(call_pairs)} + abstain pairs {len(abstain)} = {len(mixed)}")


if __name__ == "__main__":
    main()
