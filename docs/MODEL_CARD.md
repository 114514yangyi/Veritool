# Model card: veritool Qwen3-4B tool-calling adapters

## What this is

Two LoRA adapters for `Qwen/Qwen3-4B-Instruct-2507`, trained to emit tool calls in the Qwen
`<tool_call>` format. They are research artefacts for a post-training experiment, not a product
model.

| Arm | Training data | Purpose |
|---|---|---|
| `sft_clean` | 3,000 rows, no augmentation | control: does SFT alone help? |
| `sft_robust` | 3,000 rows, 1,000 of them augmented (schema rename, distractor tools, missing argument → ask) | does targeted augmentation help specifically where the baseline fails? |
| `dpo_mixed` / `dpo_3k` | preference pairs built by the verifier | **negative result**; not recommended for use |

## Training data

| Source | Licence | Role | Rows used |
|---|---|---|---:|
| `Team-ACE/ToolACE` | Apache-2.0 | call-shaped SFT corpus | 10,491 adapted |
| `nvidia/When2Call` | CC-BY-4.0 | abstention and clarification | 12,777 adapted |

Composition per arm is quota-controlled: **70 % call, 20 % abstain, 10 % plain answer**. Uniform
sampling inherits the corpus's 55 % abstention rate, which teaches the model to stop calling
(see `docs/TRAINING.md`).

Splits: 1,536 tool names are held out entirely for OOD evaluation; train/dev/OOD are separated by
**tool family**, not by row. Leakage check: 0 held-out names in train.

## Intended use

- Research on tool-calling post-training and on evaluation methodology.
- Reproducing the numbers in `docs/RESULTS.md`.

## Out of scope

- **Not** a drop-in assistant. It is a 4B model trained for one epoch on 3,000 examples.
- **Not** evaluated on multi-turn tool use: the BFCL `multi_turn_*` categories are not covered.
- **Not** evaluated for safety, refusal of harmful requests, or non-English behaviour.
- **Not** to be compared against public BFCL leaderboard numbers: the subset is 50 cases per
  category, greedy decoding, and the scorer is this repository's matcher, not BFCL's full AST
  checker.

## Evaluation summary

50 cases per BFCL category, 200 OOD cases, greedy decoding, one seed.

| Arm | BFCL overall | OOD (unseen tools) |
|---|---:|---:|
| base Qwen3-4B-Instruct-2507 | **0.940** | 0.655 |
| `sft_clean` | 0.930 | **0.735** |
| `sft_robust` | 0.935 | 0.725 |
| `dpo_*` | 0.665 – 0.885 | 0.675 – 0.695 |

The only positive result is the OOD gain (+7 points, concentrated in argument matching). BFCL is
flat within noise. DPO degraded at least one category in both attempts.

## Limitations

1. **One seed per arm.** Category differences of ±4 points are within noise at n=50.
2. **Fine-grained criterion.** The BFCL matcher accepts a call when all reference arguments match;
   it does not execute Python values.
3. **No multi-turn supervision or evaluation.**
4. **Qwen 4B only.** No claim about scaling.
5. **DPO data is small and synthetic** (232 call pairs, 400 synthesised abstention pairs).

## Licence and attribution

Adapter weights inherit the base model's licence. Training data keeps its upstream terms
(Apache-2.0, CC-BY-4.0); see `THIRD_PARTY.md` and `docs/DATA_CARD.md`. The verifier, data pipeline
and evaluation code in this repository are MIT.
