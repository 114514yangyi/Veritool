#!/usr/bin/env bash
# Fetch pinned upstream dependencies into $THIRD_PARTY_ROOT (default: ./third_party).
# Set GIT_MIRROR=https://ghproxy.net/ when GitHub is not directly reachable.
set -euo pipefail

ROOT="${THIRD_PARTY_ROOT:-$(cd "$(dirname "$0")/.." && pwd)/third_party}"
MIRROR="${GIT_MIRROR:-}"
mkdir -p "$ROOT"

fetch_pinned() {
  local name="$1" url="$2" sha="$3"
  if [ -d "$ROOT/$name/.git" ]; then
    echo "[skip] $name already present"
    return
  fi
  echo "[fetch] $name @ $sha"
  git init -q "$ROOT/$name"
  git -C "$ROOT/$name" remote add origin "${MIRROR}${url}"
  git -C "$ROOT/$name" fetch -q --depth 1 origin "$sha"
  git -C "$ROOT/$name" checkout -q FETCH_HEAD
}

# Training framework (Apache-2.0): QLoRA SFT / DPO entry points.
fetch_pinned LLaMA-Factory https://github.com/hiyouga/LLaMA-Factory \
  1dd33bae0f560f05549a9fd9a9492348ee2589a6

# BFCL v4 data and checkers (Apache-2.0): evaluation only, never training data.
fetch_pinned gorilla https://github.com/ShishirPatil/gorilla \
  6ea57973c7a6097fd7c5915698c54c17c5b1b6c8

echo "done -> $ROOT"
