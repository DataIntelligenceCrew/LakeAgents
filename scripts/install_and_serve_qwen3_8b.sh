#!/usr/bin/env bash
# Login-node entrypoint: download Qwen3-8B, then submit a GPU serve job.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

bash "$ROOT/scripts/setup_qwen3_8b.sh"

echo "[install] SLURM partitions:"
sinfo -s || true
echo "[install] GPU nodes:"
sinfo -N -o '%N %P %G %t' | awk 'NR==1 || tolower($0) ~ /gpu|a100|h100|h200/' || true

PARTITION="${SLURM_PARTITION:-}"
if [[ -z "$PARTITION" ]]; then
  for candidate in gpu-A100 gpu-H200 gpu-H100 gpu; do
    if sinfo -h -o '%P' | sed 's/\*$//' | grep -qx "$candidate"; then
      PARTITION="$candidate"
      break
    fi
  done
fi

if [[ -z "$PARTITION" ]]; then
  echo "No GPU partition found. Expected gpu-A100 or gpu-H200." >&2
  exit 1
fi

echo "[install] submitting serve job to partition=$PARTITION account=rc_general"
JOB_ID="$(sbatch --parsable --partition="$PARTITION" "$ROOT/scripts/serve_qwen3_8b.sbatch")"
echo "[install] submitted job $JOB_ID"
echo "[install] watch with: squeue -j $JOB_ID"
echo "[install] logs: logs/qwen3_8b_${JOB_ID}.out"
echo "[install] endpoint file after start: \$HOME/qwen3_8b_endpoint.txt"
