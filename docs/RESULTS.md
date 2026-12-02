# Results: Qwen3-4B SFT arms on BFCL v4 and unseen tools

Two SFT arms, 3,000 examples each, one epoch, QLoRA. Base model: `Qwen3-4B-Instruct-2507`.
Greedy decoding, 50 cases per BFCL category, 200 OOD cases.

## BFCL v4 subset

| category | base | clean SFT | robust SFT | Δ clean | Δ robust |
|---|---:|---:|---:|---:|---:|
| simple_python | 1.000 | 0.980 | 0.980 | −0.020 | −0.020 |
| multiple | 0.940 | 0.840 | **0.920** | **−0.100** | **−0.020** |
| parallel | 0.880 | **0.920** | 0.880 | +0.040 | +0.000 |
| irrelevance | 0.940 | 0.980 | 0.960 | +0.040 | +0.020 |
| **overall** | **0.940** | 0.930 | 0.935 | −0.010 | −0.005 |

## OOD: unseen tool families

1,536 tool names were removed from training, so nothing here can be answered by recall.

| run | correct | arguments | schema | tool name | parse | abstain |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.655 | 0.697 | 0.978 | 0.983 | 0.950 | 0.318 |
| clean SFT | **0.735** | 0.775 | 0.978 | 0.989 | 0.940 | 0.455 |
| robust SFT | 0.725 | **0.781** | 0.983 | 0.994 | 0.960 | 0.318 |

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
- **No DPO.** The verifier-driven preference stage has code and a config
  (`configs/llamafactory/qwen3_4b_dpo.yaml`) but has not been run.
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
