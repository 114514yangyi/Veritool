# Training recipe and the three iterations it took

This is the record of how the SFT arms were built, including the two failures. The failures are
kept because each one is a concrete lesson about what a training set must contain, and because a
"we tuned hyperparameters" story would hide the actual work.

## Recipe

| Item | Value |
|---|---|
| Base | Qwen3-4B-Instruct-2507 |
| Method | 4-bit QLoRA, LoRA r=16, α=32, all linear layers |
| Template | `qwen3_nothink`, tools via the Qwen tool format |
| Data | 3,000 examples per arm, one epoch |
| Batch | 4 × grad-accum 4 (effective 16) |
| LR | 1e-4 cosine, 3 % warmup |
| Seq len | 1536 (p95 of the corpus is 1,105) |
| Hardware | 1 × RTX 4090, 28–50 min per arm |

Data composition is **controlled**, not sampled uniformly: 70 % call, 20 % abstain, 10 % plain
answer. The source corpus is 55 % abstention, and uniform sampling inherits that.

## Iteration 1 — the model stopped calling

| BFCL | base | v1 |
|---|---:|---:|
| simple_python | 1.00 | 0.80 |
| multiple | 0.94 | 0.72 |
| parallel | 0.88 | 0.44 |
| irrelevance | 0.94 | 0.98 |

Average calls on simple_python fell from 1.00 to 0.82: the model was answering instead of
calling. Traces showed it asking for parameters that were already present:

> "To proceed, I need to know the specific x-value... Could you please provide that?"

Cause: the clean arm's 3,000 rows contained only **1,124 call examples** and **1,876
do-not-call** examples. Two sources compounded: the corpus is mostly abstention, and the
`drop_argument` augmentation teaches "ask instead of inventing".

Fix: quota sampling (70/20/10), filling any shortfall from call examples first.

## Iteration 2 — parallel calling collapsed

| BFCL | base | v2 |
|---|---:|---:|
| simple_python | 1.00 | 0.96 |
| multiple | 0.94 | 0.86 |
| parallel | 0.88 | **0.06** |
| irrelevance | 0.94 | 0.96 |

Simple recovered, but parallel emitted a single call (`avg_calls 0.90`) or refused outright:

> "The given function spotify.play only supports a single artist, therefore it cannot fulfill
> the request to play songs from both."

Not a data-volume problem: 30.6 % of the training rows were multi-call. It was a **format**
problem — each call was written as its own `function_call` turn, so the model learned "one call
per assistant turn" and stopped after the first.

Fix: render all calls of a record as consecutive `<tool_call>` blocks inside **one** assistant
message, which is exactly the format the Qwen template asks for at inference.

## Iteration 3 — the current clean arm

| BFCL | base | clean SFT |
|---|---:|---:|
| simple_python | 1.00 | 0.98 |
| multiple | 0.94 | **0.84** |
| parallel | 0.88 | **0.92** |
| irrelevance | 0.94 | 0.98 |
| average | 0.94 | 0.93 |
| **OOD (unseen tools)** | 0.655 | **0.735** |
| OOD argument match | 0.697 | 0.775 |

Training loss: 0.180.

Two conclusions:

1. **The fix worked.** Parallel went 0.06 → 0.92 with `avg_calls` 0.90 → 2.34, and the two
   previous failures were both harness/data bugs rather than "SFT does not help".
2. **Clean data cannot teach distractor handling.** `multiple` lost 10 points, the single
   largest regression, and the clean arm contains no distractor tools at all. That is what the
   robust arm's `add_distractors` augmentation is for.

The OOD gain (+8 points on tool families never seen in training) is the result that says the
training is doing something general, not just fitting the format.

## What a reader should take from this

- A training set is defined by its **composition and format**, not by its size. Both failures
  happened at 3,000 examples, both were fixed without adding data.
- Every failure was found by an evaluation category, not by the loss curve: loss fell in all
  three iterations, including the two that were worse than the base model.
- The evaluation harness is what made the difference visible. Without per-category breakdowns,
  iteration 1 would have looked like a mild average drop and iteration 2 like noise.

## Reproduce

```bash
python scripts/prepare_sft_data.py --processed ../data/processed --out ../data/sft
CUDA_VISIBLE_DEVICES=0 bash scripts/train_sft.sh clean
CUDA_VISIBLE_DEVICES=0 bash scripts/train_sft.sh robust
python -m veritool.eval.run_bfcl --adapter-path ../experiments/sft_clean_3k --out runs/sft_clean.json
python -m veritool.eval.run_ood  --adapter-path ../experiments/sft_clean_3k --out runs/ood_clean.json
```
