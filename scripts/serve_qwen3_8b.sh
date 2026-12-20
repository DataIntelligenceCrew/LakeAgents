#!/usr/bin/env bash
# Start an OpenAI-compatible Qwen3-8B server. Run this on a GPU node.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/conda_qwen3_8b.sh"

export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
PORT="${VLLM_PORT:-8080}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "No GPU detected. Do not serve Qwen3-8B on the login node." >&2
  exit 1
fi

activate_qwen_conda
echo "[serve] host=$(hostname) port=$PORT model=$MODEL_ID env=$CONDA_ENV_NAME"
nvidia-smi -L

ENDPOINT_FILE="${ENDPOINT_FILE:-$HOME/qwen3_8b_endpoint.txt}"
{
  echo "host=$(hostname)"
  echo "port=$PORT"
  echo "base_url=http://$(hostname):$PORT/v1"
  echo "model=$MODEL_ID"
} > "$ENDPOINT_FILE"

exec vllm serve "$MODEL_ID" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --served-model-name "$MODEL_ID" \
  --dtype auto \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization 0.90 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
