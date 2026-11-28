# Baseline: Qwen3-4B-Instruct-2507 on BFCL v4 (50 cases per category)

This is the reference point every fine-tuning run in this repository is compared against.
It is **not** comparable to the public BFCL leaderboard: the subset is 50 cases per category,
generation is greedy single-sample, and scoring uses this repository's matcher rather than
BFCL's full AST checker.

## Setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-4B-Instruct-2507` (local copy, bf16) |
| Data | `gorilla` @ `6ea57973`, `bfcl_eval/data/BFCL_v4_*.json` |
| Categories | `simple_python`, `multiple`, `parallel`, `irrelevance` |
| Cases | 50 per category, `offset=0` |
| Decoding | greedy, `max_new_tokens=256`, batch 16 |
| Prompt | tokenizer chat template with native `tools` (template supports tools) |
| Hardware | 1 × RTX 4090, ~6 min wall clock |
| Scorer | `veritool.eval.bfcl` (acceptable-value matching, BFCL empty-string = optional) |

## Results

| Category | n | parse rate | call correct | avg calls |
|---|---:|---:|---:|---:|
| simple_python | 50 | 1.00 | **0.92** | 1.00 |
| multiple | 50 | 1.00 | **0.90** | 1.04 |
| parallel | 50 | 1.00 | **0.88** | 2.36 |
| irrelevance (abstain) | 50 | 1.00 | **0.94** | 0.06 |
| **overall** | 200 | 1.00 | **0.91** | 1.12 |

Raw generations, parsed calls and per-case problems are kept in
`runs/base_qwen3_4b_50.json`.

Reproduce:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m veritool.eval.run_bfcl \
  --category all --limit 50 --batch-size 16 --out runs/base_qwen3_4b_50.json
```

## Where the failures are

The 9 % of expected calls that fail are not uniformly distributed. Two patterns dominate:

1. **Distractor tools.** In `multiple`, the model is given 2–5 plausible tools and sometimes
   picks a sibling (`claim_done` vs `transfer_to_human_agents`-style confusions).
2. **Parallel fan-out.** In `parallel`, `avg_calls` is 2.36 for cases that need exactly 2 or 3
   calls: the model sometimes emits an extra speculative call or drops one argument set.

Both are exactly the failure modes the robustness augmentation targets, so the fine-tuning
runs have a concrete baseline to beat rather than a number to chase.

## Two bugs this baseline found before any training started

Worth recording, because both would have been misread as "the model is bad":

1. **BFCL encodes optional arguments as an empty string.** `{"z": ["", 0]}` means "z may be
   omitted or 0". The first matcher treated `z` as required and scored a correct
   `math.hypot` call as wrong. Fixed in `match_one_call`, covered by
   `test_optional_argument_may_be_omitted`.
2. **Parallel calls arrive as several `<tool_call>` blocks.** The first parser returned only
   the first JSON object, which scored `parallel` at **0.00** while `avg_calls` was exactly
   1.0 — the tell that the parser, not the model, was broken. Extraction now scans every
   balanced block with string-aware bracket matching; `parallel` is 0.88.

## Caveats

- 50 cases per category is enough to rank differences of ~5 points, not ~1 point.
- Greedy decoding hides run-to-run variance; the sweep reports a single sample.
- The scorer checks name and arguments against acceptable values. It does not reproduce
  BFCL's full AST equivalence, so absolute numbers will not match the public leaderboard.
- The `irrelevance` category has no answer file by construction; "call correct" there means
  "no tool was called".
