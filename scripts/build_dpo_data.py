#!/usr/bin/env python
"""Build preference pairs from the SFT model's own failures.

    python scripts/build_dpo_data.py --adapter-path ../experiments/sft_robust_3k \
        --data ../data/sft/robust/train.json --samples 4 --limit 1200

The verifier decides the ranking, not a human and not another model:

* output has no call                      → 0
* has a call                              → 1
* tool name matches the reference         → +1
* arguments validate against the schema   → +1
* arguments equal the reference           → +1
* extra arguments                         → −1

A pair is kept only when the better answer scores at least 3 and the margin is at least 1,
so the model is not trained on the difference between two equally wrong answers.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from veritool.verifier import extract_calls, score_output  # noqa: E402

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


def reference_call(row: dict) -> dict | None:
    """Read the reference call from either representation.

    The SFT data moved to rendering calls as `<tool_call>` blocks inside an assistant message;
    an older builder wrote them as `function_call` turns. Both are accepted so the script keeps
    working across data versions — the first version of this function only understood the old
    shape and returned None for every row, which silently produced zero pairs.
    """
    for turn in row["conversations"]:
        if turn.get("from") == "function_call":
            try:
                return json.loads(turn["value"])
            except json.JSONDecodeError:
                continue
        calls, _ = extract_calls(turn.get("value") or "")
        if calls:
            return calls[0]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/data/huyang/models/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--data", type=Path, required=True, help="sharegpt SFT data")
    parser.add_argument("--out", type=Path, default=ROOT.parent / "data/dpo")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--limit", type=int, default=1200)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map={"": "cuda:0"}, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    rows = json.loads(Path(args.data).read_text(encoding="utf-8"))[: args.limit]
    pairs: list[dict] = []
    stats = {"prompts": 0, "kept": 0, "no_better": 0, "errors": 0}

    for row in rows:
        stats["prompts"] += 1
        try:
            tools = json.loads(row["tools"])
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["conversations"][0]["value"]}],
                tools=tools,
                add_generation_prompt=True,
                tokenize=False,
            )
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072).to(model.device)
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    num_return_sequences=args.samples,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            texts = tokenizer.batch_decode(output[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            ref = reference_call(row)
            scored = sorted(((score_output(t, tools, ref), t) for t in texts), key=lambda item: item[0], reverse=True)
            best_score, best = scored[0]
            worst_score, worst = scored[-1]
            if best_score < 3 or best_score - worst_score < 1 or best.strip() == worst.strip():
                stats["no_better"] += 1
                continue
            pairs.append(
                {
                    "conversations": [{"from": "human", "value": row["conversations"][0]["value"]}],
                    "chosen": {"from": "gpt", "value": best},
                    "rejected": {"from": "gpt", "value": worst},
                    "tools": row["tools"],
                    "scores": {"chosen": best_score, "rejected": worst_score},
                }
            )
            stats["kept"] += 1

        except Exception as exc:  # one malformed record must not end a long sampling run
            stats["errors"] += 1
            print(f"[skip] {row.get('id')}: {type(exc).__name__}: {exc}", flush=True)
            continue

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
    (args.out / "dataset_info.json").write_text(json.dumps(DATASET_INFO, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"written -> {args.out} ({len(pairs)} pairs)")


if __name__ == "__main__":
    main()
