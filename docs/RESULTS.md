# Results: Qwen3-4B SFT arms on BFCL v4 and unseen tools

Two SFT arms, 3,000 examples each, one epoch, QLoRA. Base model: `Qwen3-4B-Instruct-2507`.
Greedy decoding, 50 cases per BFCL category, 200 OOD cases.

## BFCL v4 subset

| arm | simple | multiple | parallel | irrelevance | overall | OOD correct |
|---|---:|---:|---:|---:|---:|---:|
| base | 1.000 | 0.940 | 0.880 | 0.940 | **0.940** | 0.655 |
| clean SFT | 0.980 | 0.840 | **0.920** | 0.980 | 0.930 | **0.735** |
| robust SFT | 0.980 | **0.920** | 0.880 | 0.960 | 0.935 | 0.725 |
| + DPO (call-only pairs) | 0.980 | 0.920 | 0.880 | 0.760 | 0.885 | 0.695 |
| + DPO (mixed pairs) | 0.960 | 0.900 | **0.000** | 0.800 | 0.665 | 0.675 |

## OOD: unseen tool families

1,536 tool names were removed from training, so nothing here can be answered by recall.

| run | correct | arguments | schema | tool name | parse | abstain |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.655 | 0.697 | 0.978 | 0.983 | 0.950 | 0.318 |
| clean SFT | **0.735** | 0.775 | 0.978 | 0.989 | 0.940 | 0.455 |
| robust SFT | 0.725 | **0.781** | 0.983 | 0.994 | 0.960 | 0.318 |

## DPO: two attempts, two opposite failures

DPO was run twice from the robust adapter, with preference pairs built by the verifier.

**Attempt 1 — 232 pairs, every chosen answer a tool call.** Training never reached reward
accuracy above 0.5 (0.39 → 0.45 → 0.31), and the model learned to call unconditionally:
BFCL irrelevance 0.960 → 0.760, OOD abstention 0.318 → 0.045. Every pair taught "this call is
better than that call"; none taught "do not call".

**Attempt 2 — 632 pairs: the same 232 call pairs plus 400 abstention pairs** (a correct answer
paired with a call that should not have been made). Training looked healthy this time (accuracy
0.70 → 0.95, margin +5 → +15), and irrelevance recovered slightly to 0.800 — but **parallel
collapsed to 0.000** with exactly one call per request, and OOD fell to 0.675.

The two failures are mirror images: a set of call-only pairs teaches "always call", a set that
is 63 % abstention teaches "call once at most". The second effect is the same one that broke the
first SFT arm, which is a useful reminder that the call/no-call ratio is the dominant variable in
this pipeline, not the optimisation algorithm.

**Conclusion: DPO did not improve anything at this scale.** 232 pairs from a 4B model's own
samples are too few and too fine-grained (a third differed by a single argument), and the two
boundaries that matter — call versus not-call, one call versus many — cannot both be taught by a
single unbalanced mixture. The honest state is "implemented and measured, negative result".

## What the numbers say

**1. Robust data recovered the distractor category, which is what it was built for.**

`multiple` fell 10 points in the clean arm and only 2 in the robust arm. The clean arm contains
no distractor tools at all; the robust arm carries 30 % `add_distractors` rows. The category
went 0.940 → 0.840 → 0.920 while everything else stayed roughly flat: this is a data-composition
effect, not a training-noise effect.

**2. Generalisation to unseen tools improved by 7–8 points, and the gain is in the arguments.**

`correct` went 0.655 → 0.735 and `argument_match_rate` 0.697 → 0.775, while parsing, tool-name
accuracy and schema validity were already at 0.98–0.99 and did not move. The model did not get
better at *format*; it got better at *filling arguments for tools it has never seen*. That is the
one result here that a format-only baseline could not produce.

**3. On BFCL overall, nothing improved.**

0.940 → 0.930 → 0.935. With 50 cases per category, one case is 2 points, so a 0.5-point
difference is noise. The honest reading is **"no change"**, not "a small gain": SFT on this data
traded category by category (parallel up in clean, multiple down) and came out level.

**4. The two arms are not ordered by overall score.**

Robust is better where it was designed to be (multiple, arguments on OOD) and slightly worse
elsewhere (parallel, irrelevance). Reporting one average would have hidden exactly the effect the
experiment was built to show.

## What this does not show

- **No BFCL improvement.** If the goal is a leaderboard number, this recipe does not deliver one;
  the base model is already strong on these four categories.
- **No variance.** One seed per arm. Category differences of ±4 points are within noise.
- **DPO is negative.** Both attempts are reported above; neither improved any metric and both
  degraded at least one. The code path is complete, the verdict is not.
- **No multi-turn BFCL categories.** `multi_turn_base`, `multi_turn_miss_func` and friends are
  untouched; the trained model has no multi-turn supervision.

## The two failures behind these numbers

Both arms that produced the table are the third attempt. The first collapsed task success by
teaching the model to stop calling; the second collapsed parallel calling because multi-call
examples were formatted as separate assistant turns. Both are documented in
[`TRAINING.md`](TRAINING.md), including the traces. Loss fell in all three attempts — the
per-category breakdown is what made the difference visible.

## Reproduce

```bash
python scripts/prepare_sft_data.py --processed ../data/processed --out ../data/sft
CUDA_VISIBLE_DEVICES=0 bash scripts/train_sft.sh clean
CUDA_VISIBLE_DEVICES=0 bash scripts/train_sft.sh robust

python -m veritool.eval.run_bfcl --adapter-path ../experiments/sft_clean_3k  --out runs/sft_clean.json
python -m veritool.eval.run_bfcl --adapter-path ../experiments/sft_robust_3k --out runs/sft_robust.json
python -m veritool.eval.run_ood  --adapter-path ../experiments/sft_clean_3k  --out runs/ood_clean.json
python -m veritool.eval.run_ood  --adapter-path ../experiments/sft_robust_3k --out runs/ood_robust.json

python -m veritool.eval.compare --run base=runs/base_qwen3_4b_50.json \
  --run clean=runs/sft_clean.json --run robust=runs/sft_robust.json --out runs/RESULTS_BFCL.md
python -m veritool.eval.compare_ood --run base=runs/ood_base.json \
  --run clean=runs/ood_clean.json --run robust=runs/ood_robust.json
```
