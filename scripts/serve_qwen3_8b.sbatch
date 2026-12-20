#!/bin/bash
#SBATCH --job-name=qwen3-8b
#SBATCH --account=rc_general
#SBATCH --partition=gpu-A100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/qwen3_8b_%j.out
#SBATCH --error=logs/qwen3_8b_%j.err

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"
mkdir -p logs

echo "[sbatch] host=$(hostname) job=${SLURM_JOB_ID:-none}"
nvidia-smi -L
bash "$ROOT/scripts/serve_qwen3_8b.sh"
