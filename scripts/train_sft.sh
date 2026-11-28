#!/usr/bin/env bash
# Run one SFT arm. Two environment workarounds are required on this machine:
#
#   1. NCCL_P2P_DISABLE / NCCL_IB_DISABLE — RTX 40-series initialisation fails in accelerate
#      without them on this setup.
#   2. gradient_checkpointing: false — LLaMA-Factory 0.9.6 calls
#      `_gradient_checkpointing_enable(every_n_layers=...)`, which transformers 5.17 removed.
#      A 4B QLoRA run at batch 2 / 1536 tokens fits in 24 GB without it.
#
# Usage: bash scripts/train_sft.sh clean        # or: robust
set -euo pipefail

ARM="${1:?usage: train_sft.sh <clean|robust>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH=/data/huyang/miniconda/envs/agentrel/bin:$PATH
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export HF_HOME=/data/huyang/.cache/huggingface
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

echo "[train] arm=$arm gpu=$CUDA_VISIBLE_DEVICES"
exec llamafactory-cli train "$ROOT/configs/llamafactory/qwen3_4b_sft_${ARM}.yaml"
