#!/usr/bin/env bash
# Locate conda, install Miniconda if needed, and activate the Qwen3 env.

CONDA_ENV_NAME="${CONDA_ENV_NAME:-qwen3-8b}"
CONDA_PYTHON_VERSION="${CONDA_PYTHON_VERSION:-3.11}"
MINICONDA_DIR="${MINICONDA_DIR:-$HOME/miniconda3}"

_qwen_find_conda() {
  if command -v conda >/dev/null 2>&1; then
    command -v conda
    return 0
  fi
  local candidate
  for candidate in \
    "$MINICONDA_DIR/bin/conda" \
    "$HOME/anaconda3/bin/conda" \
    "$HOME/miniconda/bin/conda" \
    "/opt/conda/bin/conda"
  do
    if [[ -x "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

_qwen_try_module_conda() {
  if ! command -v module >/dev/null 2>&1; then
    return 1
  fi
  local name
  for name in conda anaconda miniconda python3/anaconda; do
    if module load "$name" >/dev/null 2>&1; then
      echo "[conda] loaded module $name"
      return 0
    fi
  done
  return 1
}

ensure_conda() {
  if _qwen_find_conda >/dev/null; then
    return 0
  fi
  _qwen_try_module_conda || true
  if _qwen_find_conda >/dev/null; then
    return 0
  fi

  echo "[conda] conda not found; installing Miniconda into $MINICONDA_DIR"
  local installer="/tmp/Miniconda3-latest-Linux-x86_64.sh"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh" -o "$installer"
  elif command -v wget >/dev/null 2>&1; then
    wget -q "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh" -O "$installer"
  else
    echo "Need curl or wget to install Miniconda." >&2
    return 1
  fi
  bash "$installer" -b -p "$MINICONDA_DIR"
  rm -f "$installer"
}

activate_qwen_conda() {
  ensure_conda
  local conda_bin conda_base
  conda_bin="$(_qwen_find_conda)"
  conda_base="$("$conda_bin" info --base)"
  # shellcheck disable=SC1091
  source "$conda_base/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV_NAME"
}

create_qwen_conda_env() {
  ensure_conda
  local conda_bin conda_base
  conda_bin="$(_qwen_find_conda)"
  conda_base="$("$conda_bin" info --base)"
  # shellcheck disable=SC1091
  source "$conda_base/etc/profile.d/conda.sh"

  if conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV_NAME"; then
    echo "[conda] env $CONDA_ENV_NAME already exists"
  else
    echo "[conda] creating env $CONDA_ENV_NAME with python=$CONDA_PYTHON_VERSION"
    conda create -y -n "$CONDA_ENV_NAME" "python=$CONDA_PYTHON_VERSION"
  fi
  conda activate "$CONDA_ENV_NAME"
  python - <<'PY'
import sys
print("[conda] python", sys.version)
if sys.version_info < (3, 10):
    raise SystemExit("Need Python >= 3.10 for current vLLM / Qwen3.")
PY
}
