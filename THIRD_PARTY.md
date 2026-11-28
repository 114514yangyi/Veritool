# THIRD_PARTY

Upstream code used by VeriTool. Fetched at a pinned commit by
`scripts/fetch_third_party.sh` into `third_party/`, which is not tracked by this
repository. No upstream file is modified; all glue code lives in `src/veritool/`.

| Project | Upstream | Licence | Pinned commit | Used for |
|---|---|---|---:|---|
| LLaMA-Factory | hiyouga/LLaMA-Factory | Apache-2.0 | `1dd33bae0f560f05549a9fd9a9492348ee2589a6` | QLoRA SFT and DPO training entry points |
| gorilla (BFCL) | ShishirPatil/gorilla | Apache-2.0 | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | BFCL v4 data files, AST and executable checkers |

## Boundaries

- **BFCL test data is evaluation-only.** It never enters training, including in augmented
  form. `bfcl_eval/data/BFCL_v4_*.json` is read by `src/veritool/eval/` and nothing else.
- Training data is built from public function-calling corpora and this project's own
  augmentation code; the exact sources and licences are recorded in `docs/DATA_CARD.md`.
- LLaMA-Factory's own example configs and boilerplate are not claimed as this project's
  work; the contribution is the data pipeline, the verifier and the preference-pair
  construction.
- Leaderboard scores produced by BFCL's own submission flow are not reported as results
  of this project; all reported numbers are produced by `src/veritool/eval/` on a fixed,
  documented subset.
