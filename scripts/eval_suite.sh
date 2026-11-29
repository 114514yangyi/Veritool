#!/usr/bin/env bash
# Evaluate base + both SFT arms on the BFCL subset and write a comparison table.
#
#    CUDA_VISIBLE_DEVICES=5 bash scripts/eval_suite.sh
#
# Runs sequentially on one GPU: this machine allows two at a time, and a 4B model gets no
# faster by splitting it across two cards for this workload. Override ADAPTER_ROOT if the
# training output lives elsewhere.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data/huyang/miniconda/envs/agentrel/bin/python
MODEL="${MODEL:-/data/huyang/models/Qwen3-4B-Instruct-2507}"
OUT="${OUT:-$ROOT/runs}"
LIMIT="${LIMIT:-50}"
BATCH="${BATCH:-16}"

export PYTHONPATH="$ROOT/src"
export HF_HOME=/data/huyang/.cache/huggingface
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_one() {
  local name="$1" adapter="${2:-}"
  local target="$OUT/$name.json"
  if [ -f "$target" ]; then
    echo "[skip] $name already evaluated ($target)"
    return
  fi
  local args=(--model-path "$MODEL" --category all --limit "$LIMIT" --batch-size "$BATCH" --out "$target")
  if [ -n "$adapter" ]; then
    args+=(--adapter-path "$adapter")
  fi
  echo "[eval] $name"
  "$PY" -m veritool.eval.run_bfcl "${args[@]}"
}

run_one base_qwen3_4b_50 ""
run_one sft_clean  "${ADAPTER_CLEAN:-/data/huyang/interviewProject/experiments/sft_clean_3k}"
run_one sft_robust "${ADAPTER_ROBUST:-/data/huyang/interviewProject/experiments/sft_robust_3k}"

echo "[compare]"
"$PY" -m veritool.eval.compare \
  --run "base=$OUT/base_qwen3_4b_50.json" \
  --run "sft_clean=$OUT/sft_clean.json" \
  --run "sft_robust=$OUT/sft_robust.json" \
  --title "Qwen3-4B · BFCL v4 subset" \
  --out "$OUT/RESULTS.md"
