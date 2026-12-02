# VeriTool

**Verifier-driven post-training for tool-calling models.**

VeriTool turns a schema-and-execution verifier into three things at once: a data filter,
a hard-negative miner, and a preference-pair generator. The result is a small QLoRA
post-training pipeline (SFT → DPO) that measurably reduces the four failure modes that
dominate tool calling.

> Status: **working end to end**. Base model, two SFT arms and both evaluation suites are
> measured; results are in [`docs/RESULTS.md`](docs/RESULTS.md). DPO was run and did not help
> (both attempts are documented); multi-turn evaluation is not covered.

---

## The four failures worth fixing

These are not hypothetical — each is an official category in BFCL v4, and each is visible
in a single generated call.

**1. Invents a missing argument.** (`multi_turn_miss_param`)

> User: *"Move `final_report.pdf` from the document directory to `temp`, create the directory if needed."*
> Model: calls `move_file(path="final_report.pdf", destination="temp")` with a guessed root path.

The correct behaviour is to ask, not to fill the gap.

**2. Calls an irrelevant tool.** (`irrelevance`)

> User: *"Triangle with base 10 m and height 5 m — compute the area."*
> Available tool: `determine_body_mass_index(weight, height)`.
> Model: calls the BMI tool.

The correct behaviour is to answer directly and say no tool applies.

**3. Ignores a schema change.** Field renamed or enum widened, model keeps emitting the old form.

**4. Picks the wrong sibling tool.** `get_order` / `get_order_detail` / `search_orders`
coexist, the model picks the plausible-looking one.

Text-only SFT on clean data does not fix these, because clean data contains none of them.

## Method

```
public call data ──► normalise ──► dedup ──► tool-family split (train / dev / OOD)
                                      │
                                      ├──► robustness augmentation ──┐
                                      │   schema perturbation        │
                                      │   distractor tools           ├──► SFT
                                      │   missing-arg → ask          │
                                      │   irrelevant → no call       │
                                      │   error feedback in context   │
                                      ▼                              │
                              verifier (4 checks)                    │
                                      │                              │
                        model rollouts + verifier ranking            │
                                      │                              │
                              preference pairs ──────────────► DPO ──┘
                                      │
                                      ▼
                        BFCL v4 subset + OOD robustness set + cost
```

## The verifier

A pure function over (model output, tool set, environment state) returning a structured
verdict rather than a single bit:

```json
{
  "parsed": true,
  "tool_name_ok": true,
  "schema_ok": false,
  "execution_ok": false,
  "error_type": "missing_required_argument",
  "missing": ["directory_path"],
  "recoverable": true
}
```

Four checks, in order: **parsable → tool exists → arguments satisfy JSON Schema →
the call executes and the environment reaches the expected state.**

The verdict is reused four ways, which is the point of building it as a component instead
of a script:

1. filter noisy public data before SFT;
2. tabulate error types for failure analysis;
3. mine hard negatives from the model's own real mistakes;
4. rank rollouts to build `chosen` / `rejected` DPO pairs.

## Training data

| Group | Construction | Teaches |
|---|---|---|
| Clean positives | public function-calling data, deduplicated | base format and semantics |
| Schema perturbation | field rename, enum change, extra optional fields | read the schema, do not memorise it |
| Distractor tools | 2–3 near-identical tool names | select the right tool |
| Missing-argument | target answer is a clarifying question | ask instead of inventing |
| Irrelevant request | target answer is no call + direct reply | abstain |
| Error feedback | tool error injected into the next turn | read and repair |
| Tool-family holdout | whole tool families removed from training | measure generalisation, not recall |

Splits are made **by tool family**, not by row, so the OOD number means something.

## Training

- **Base model:** Qwen3-4B-Instruct-2507, 4-bit QLoRA (NF4 + double quant), loss on
  assistant turns only.
- **Stage 1 — SFT** on clean + robustness data at matched token/step budget against a
  clean-only control, so the augmentation's contribution is separable.
- **Stage 2 — DPO** on pairs sampled from the SFT model and ranked by the verifier, with
  a frozen reference model and `beta` controlling divergence. Pairs with ambiguous margins
  are dropped rather than guessed.

PPO/GRPO is deliberately out of scope for v1: multi-turn rollout cost is high and an
unvalidated reward invites reward hacking. SFT + verifier-ranked DPO already isolates the
contribution of data and of verification.

## Evaluation

| Layer | Set | Metric |
|---|---|---|
| In-distribution | BFCL v4 fixed subset | AST accuracy, executable accuracy |
| Robustness | self-built OOD set (unseen tool families) | task success, schema-valid rate, irrelevant-call rate, clarification accuracy |
| End-to-end | multi-turn agent tasks | success, recovery rate, tokens, latency |

Reported as a table, one row per stage, so every delta is attributable:

| Stage | BFCL | Schema-valid | Irrelevant-call | OOD success | Tokens |
|---|---|---|---|---|---|
| base | | | | | |
| clean SFT | | | | | |
| robustness SFT | | | | | |
| + DPO | | | | | |

An improvement that arrives with a large increase in output length or refusal rate is
reported as a cost, not as a win.

## Anti-leakage rules

- BFCL test files never enter training, including in augmented form.
- Near-duplicate detection runs on tool name, schema, argument set and task text together,
  not on task text alone.
- The OOD split is fixed before any training run and is not used for checkpoint selection.
- Baseline and fine-tuned runs share prompt template, max tokens, temperature and stop
  conditions; tokenizer and chat-template changes are recorded per run.

## Quickstart

```bash
bash scripts/setup_env.sh
bash scripts/fetch_third_party.sh

python -m veritool.data.build --config configs/data_3k.yaml
python -m veritool.train sft --config configs/qwen3_4b_sft.yaml
python -m veritool.train dpo --config configs/qwen3_4b_dpo.yaml
python -m veritool.eval --config configs/eval_bfcl.yaml
```

## Repository layout

Docs: [`RESULTS.md`](docs/RESULTS.md) · [`TRAINING.md`](docs/TRAINING.md) ·
[`INTERVIEW_REPORT.md`](docs/INTERVIEW_REPORT.md) · [`MODEL_CARD.md`](docs/MODEL_CARD.md)

```
src/veritool/
  data/       normalise, dedup, split, robustness augmentation
  verifier/   four-level verdict, error taxonomy, preference-pair ranking
  train/      SFT and DPO entry points (wrapping LLaMA-Factory)
  eval/       BFCL adapter, OOD set, cost accounting
configs/      data / train / eval configs
scripts/      setup, third-party fetch, one-click reproduction
docs/         data card, experiment report, model card
```

## Status

| Component | State |
|---|---|
| Repo scaffold, protocol docs | done |
| Verifier: four-level verdict, error taxonomy, schema normalisation | done |
| Preference-pair construction (margin + length guard) | done |
| BFCL v4 adapter + baseline sweep (200 cases) | done |
| Two SFT arms trained and evaluated (`docs/RESULTS.md`) | done |
| Data pipeline: adapt, dedup, tool-family split, augmentation | done |
| Robustness augmentation | done |
| SFT baseline (clean vs robustness) | done: BFCL flat, OOD +7 |
| Verifier-ranked DPO | run, negative result (`docs/RESULTS.md`) |
| OOD tool-family evaluation (`eval/ood.py`, `eval/run_ood.py`) | done |

## Relation to prior work

Training runs on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) (Apache-2.0);
evaluation uses the BFCL v4 data and checkers from
[gorilla](https://github.com/ShishirPatil/gorilla) (Apache-2.0). Both are pinned by commit
in `THIRD_PARTY.md` and fetched by `scripts/fetch_third_party.sh`. The data construction,
the verifier, the preference-pair pipeline and the OOD protocol are implemented in this
repository; upstream benchmark scores are never presented as results of this project.

## License

MIT for this repository's code. Upstream components keep their own licences.
