#!/usr/bin/env bash
# Install vLLM and download Qwen/Qwen3-8B on a login node.
# GPU nodes on this cluster may not have internet, so download here first.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/conda_qwen3_8b.sh"

export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"

echo "[setup] host=$(hostname)"
echo "[setup] conda_env=$CONDA_ENV_NAME"
echo "[setup] HF_HOME=$HF_HOME"
echo "[setup] model=$MODEL_ID"

create_qwen_conda_env

mkdir -p "$HF_HOME"
python -m pip install -U pip wheel
python -m pip install -U "vllm>=0.8.5" "huggingface_hub>=0.23" "transformers>=4.51.0"

python - <<PY
from huggingface_hub import snapshot_download
path = snapshot_download(repo_id="${MODEL_ID}")
print("[setup] downloaded to", path)
PY

echo "[setup] done"
echo "[setup] next: request a GPU, then run scripts/serve_qwen3_8b.sh"
