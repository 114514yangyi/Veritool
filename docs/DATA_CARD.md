# Data card

Everything the fine-tuning runs consume, where it came from, and how it was cut. Numbers below
are produced by `python -m veritool.data.build` and stored in `data/processed/stats.json`.

## Sources

| Source | HF repo | Licence | Role | Raw rows | Adapted |
|---|---|---|---|---:|---:|
| ToolACE | `Team-ACE/ToolACE` | Apache-2.0 | call-shaped SFT corpus | 11,300 | 10,491 (92.8 %) |
| When2Call | `nvidia/When2Call` (`train/when2call_train_sft.jsonl`) | CC-BY-4.0 | abstention and clarification | 15,000 | 12,777 (85.2 %) |

`Salesforce/xlam-function-calling-60k` was the first choice and is **not** used: the repository
is gated and access could not be granted. `Salesforce/APIGen-MT-5k` was rejected on licence
(CC-BY-NC-4.0, non-commercial).

Rows that fail adaptation are dropped rather than repaired. The two causes are a system prompt
with no machine-readable tool array, and an assistant turn whose call syntax does not parse.

## Normalisation

Both sources publish tools as JSON *strings* using relaxed type names (`dict`, `int`, `str`).
They are normalised to standard JSON Schema by the same function the verifier uses, so the
training data and the evaluation data cannot drift apart.

Canonical record:

```json
{
  "id": "toolace-42-rename-country",
  "source": "toolace",
  "tools": [{"name": "...", "description": "...", "parameters": {JSON Schema}}],
  "messages": [{"role": "user", ...}, {"role": "assistant", "tool_calls": [...]}],
  "target": "call | text | abstain",
  "meta": {"augment": "...", "family": "...", "n_calls": 1}
}
```

## Pipeline

| Step | Result |
|---|---|
| Adapt | 23,268 records from 26,300 raw rows |
| Dedup | 23,268 → 23,081 (187 dropped) |
| Hold out tool names | 1,536 names (8 %), **0 leaked into train** |
| Split | train 17,252 · dev 701 · ood 5,128 (originals) |
| Augment train | +16,867 variants → **train 34,119** |

Dedup fingerprints the tool set, the call signature and a case/punctuation-normalised intent —
not the answer wording, so the same question with a rephrased answer is still a duplicate.

## Splits

| Split | Rows | call | text | abstain |
|---|---:|---:|---:|---:|
| train | 34,119 | 19,581 | 5,048 | 9,490 |
| dev | 701 | 283 | 43 | 375 |
| ood | 5,128 | 2,172 | 195 | 2,761 |

OOD is defined by **unseen tool names**, not unseen rows: a record goes to OOD if any of its
tools is in the held-out set. A multi-tool record therefore drags some seen names into OOD —
that is expected, and the invariant that matters (no held-out name appears in train) is
checked and reported as `leaked_into_train = 0`.

## Augmentation

Applied to the train split only. Dev and OOD stay clean so they measure unassisted behaviour.

| Kind | Count | What changes | Correct answer stays valid because |
|---|---:|---|---|
| `rename_parameters` | 6,319 | one parameter renamed in the schema **and** in the call | the call is rewritten with the schema |
| `add_distractors` | 6,631 | 2 near-identical sibling tools added | the expected tool name is untouched |
| `drop_argument` | 3,917 | a required value is removed from the prompt and the call; target becomes a clarification | the value is verified to be absent from the prompt before the variant is emitted |

The refusal variants are deliberately gated: if the argument's value cannot be located in the
user's text, no variant is produced. Otherwise the model would be taught to ask for information
it was just given — the exact failure a noisy augmentation set would introduce.

## Known limitations

1. **Clarification answers are templated** (`"I need the <field> before I can call <tool>"`).
   They teach the behaviour, not the phrasing. A model tuned on them may sound robotic.
2. **ToolACE's system prompt is dropped.** It contains the tool array as prose; the tools are
   passed structurally instead, which matches how evaluation renders them. The consequence is
   that ToolACE-specific prompt habits are not learned.
3. **Single turn only.** Multi-turn repair (tool error → corrected call) is not covered yet;
   BFCL's `multi_turn_*` categories will expose that gap and should not be reported as if it
   were trained.
4. **Tool outputs are not simulated.** ToolACE's `tool` turns are discarded, so the model does
   not learn to read an observation. Any claim about multi-turn behaviour needs the missing
   piece first.
5. **No licence audit beyond the two cards.** Both are permissive (Apache-2.0, CC-BY-4.0) and
   require attribution only; derived data keeps these terms.

## Reproduce

```bash
python -m veritool.data.build \
  --toolace ../data/toolace/data.json \
  --when2call ../data/when2call/train/when2call_train_sft.jsonl \
  --out ../data/processed --augment-copies 1
```
