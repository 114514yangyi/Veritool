#!/usr/bin/env bash
# Create the conda environment used by VeriTool.
#
# Note on CUDA: torch is pinned to 2.7.1 because that is the newest PyPI wheel still
# built against CUDA 12.6. PyPI's default wheel is CUDA 13, which needs driver >= 580.
# Change the pin only after checking `nvidia-smi`.
set -euo pipefail

ENV_NAME="${ENV_NAME:-veritool}"
PYTHON_VER="${PYTHON_VER:-3.11}"
TORCH_VER="${TORCH_VER:-2.7.1}"
TORCHVISION_VER="${TORCHVISION_VER:-0.22.1}"
TORCHAUDIO_VER="${TORCHAUDIO_VER:-2.7.1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

command -v conda >/dev/null || { echo "conda not found in PATH"; exit 1; }

echo "[1/5] conda env: $ENV_NAME (python $PYTHON_VER)"
if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
  conda create -n "$ENV_NAME" "python=${PYTHON_VER}" -y
fi
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

echo "[2/5] torch ${TORCH_VER} (cu126)"
python -m pip install -U pip setuptools wheel --retries 5 --timeout 120
python -m pip install "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}" "torchaudio==${TORCHAUDIO_VER}" \
  --retries 5 --timeout 300

echo "[3/5] upstream training framework (LLaMA-Factory, Apache-2.0)"
bash "$ROOT/scripts/fetch_third_party.sh"
python -m pip install -e "$ROOT/third_party/LLaMA-Factory" --retries 5 --timeout 300

echo "[4/5] bitsandbytes + veritool extras"
python -m pip install bitsandbytes --retries 5 --timeout 120
python -m pip install -e "$ROOT[dev]" --retries 5 --timeout 120

echo "[5/5] verify"
python - <<'EOF'
import torch, transformers, peft, trl, datasets, bitsandbytes
cuda = torch.version.cuda or "none"
assert cuda.startswith("12."), f"expected CUDA 12.x build, got {cuda}"
print("torch", torch.__version__, "| cuda", cuda, "| available", torch.cuda.is_available())
print("transformers", transformers.__version__, "| peft", peft.__version__,
      "| trl", trl.__version__, "| datasets", datasets.__version__)
print("bitsandbytes", bitsandbytes.__version__)
EOF
