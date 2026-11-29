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
| Scorer | `veritool.eval.bfcl`, BFCL-compatible string standardisation |

## Results

| Category | n | parse rate | call correct | avg calls |
|---|---:|---:|---:|---:|
| simple_python | 50 | 1.00 | **1.00** | 1.00 |
| multiple | 50 | 1.00 | **0.94** | 1.04 |
| parallel | 50 | 1.00 | **0.88** | 2.36 |
| irrelevance (abstain) | 50 | 1.00 | **0.94** | 0.06 |
| **overall** | 200 | 1.00 | **0.94** | 1.12 |

Raw generations, parsed calls and per-case problems are kept in
`runs/base_qwen3_4b_50.json`; the failure breakdown is in `docs/FAILURE_ANALYSIS.md`.

Reproduce:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m veritool.eval.run_bfcl \
  --category all --limit 50 --batch-size 16 --out runs/base_qwen3_4b_50.json
PYTHONPATH=src python -m veritool.eval.analyze \
  --run runs/base_qwen3_4b_50.json --out docs/FAILURE_ANALYSIS.md
```

## Where the failures are

Twenty of 200 cases fail, and they are concentrated:

| Kind | Cases | What it means |
|---|---:|---|
| `wrong_value` | 8 | right tool, an argument the ground truth does not accept |
| `spurious_call` | 3 | called a tool when no tool applies (`irrelevance`) |
| `partial` | 2 | parallel request where one of the expected calls is missing |
| `wrong_tool` | 1 | the expected tool was never called |

**`parallel` is the weakest category** (0.88) and its average call count is 2.36 for requests
that need exactly 2–3 calls: the model mostly fans out correctly but drops an argument set or
adds a speculative call. That is precisely what the `add_distractors` and parallel-plan
augmentation target.

## Two bugs this baseline found before any training started

Worth recording, because both would have been misread as "the model is bad":

1. **BFCL encodes optional arguments as an empty string.** `{"z": ["", 0]}` means "z may be
   omitted or 0". The first matcher treated `z` as required and scored a correct
   `math.hypot` call as wrong.
2. **Parallel calls arrive as several `<tool_call>` blocks.** The first parser returned only
   the first JSON object, which scored `parallel` at **0.00** while `avg_calls` was exactly
   1.0 — the tell that the parser, not the model, was broken.

## Scorer revision (applied after the first measurement)

The first version of the matcher compared strings case-insensitively but kept punctuation, so
`"3x^2 + 2x - 1"` did not match BFCL's accepted `"3x**2 + 2x - 1"`. BFCL's own
`standardize_string` strips spaces and `,./-_*^` before comparing, so six cases were scored
wrong. After adopting the same rule the overall number moved **0.91 → 0.94** and
`simple_python` reached 50/50.

The run file records `scorer_revision: bfcl-standardized-strings`, and `analyze.py` refuses to
silently mix eras: it re-scores every stored generation and reports the number of verdicts that
no longer match the stored ones (200/200 after the rewrite, 194/200 before it).

## Caveats

- 50 cases per category is enough to rank differences of ~5 points, not ~1 point.
- Greedy decoding hides run-to-run variance; the sweep reports a single sample.
- The scorer checks name and arguments against acceptable values. It does not reproduce
  BFCL's full AST equivalence (e.g. it does not execute Python values), so absolute numbers
  will not match the public leaderboard.
- The `irrelevance` category has no answer file by construction; "call correct" there means
  "no tool was called".
