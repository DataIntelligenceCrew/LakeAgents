#!/usr/bin/env bash
# Install vLLM and download Qwen/Qwen3-8B on a login node.
# GPU nodes on this cluster may not have internet, so download here first.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$HOME/venvs/qwen3-8b}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"

echo "[setup] host=$(hostname)"
echo "[setup] venv=$VENV_DIR"
echo "[setup] HF_HOME=$HF_HOME"
echo "[setup] model=$MODEL_ID"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "python3 is required on the login node." >&2
  exit 1
fi

"$PYTHON_BIN" - <<'PY'
import sys
print("[setup] python", sys.version)
if sys.version_info < (3, 10):
    raise SystemExit("Need Python >= 3.10 for current vLLM / Qwen3.")
PY

mkdir -p "$HF_HOME" "$(dirname "$VENV_DIR")"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install -U pip wheel
python -m pip install -U "vllm>=0.8.5" "huggingface_hub>=0.23" "transformers>=4.51.0"

python - <<PY
from huggingface_hub import snapshot_download
path = snapshot_download(repo_id="${MODEL_ID}")
print("[setup] downloaded to", path)
PY

echo "[setup] done"
echo "[setup] next: request a GPU, then run scripts/serve_qwen3_8b.sh"
