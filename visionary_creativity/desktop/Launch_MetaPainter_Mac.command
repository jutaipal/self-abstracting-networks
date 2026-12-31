#!/bin/bash
# Double-click on macOS (Apple Silicon M1/M2/M3/M4 MPS or Intel) to launch METAPAINTER STUDIO MK.IV
set -e
# Finder .command launches often omit Homebrew & user bin paths — add them explicitly!
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$cand")"
    break
  fi
done
if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: Python 3.10+ not found. Install via https://www.python.org/downloads/ or 'brew install python@3.12'."
  read -r -p "Press Enter to exit..."
  exit 1
fi

VENV_DIR="$REPO_ROOT/.venv-metapainter"
echo "=== METAPAINTER STUDIO MK.IV (macOS Desktop + iPhone/Android Wi-Fi Pairing) ==="
echo "Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"

if [ ! -d "$VENV_DIR" ]; then
  echo "[1/2] Creating isolated Python virtual environment in .venv-metapainter..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  source "$VENV_DIR/bin/activate"
  python -m pip install --upgrade pip
  echo "[2/2] Installing PyTorch (Apple Silicon MPS), Diffusers, and native WebKit desktop window..."
  python -m pip install "torch>=2.2" "diffusers>=0.28" "transformers>=4.40" "accelerate>=0.30" "pillow>=10.0" "numpy>=1.26" "scipy>=1.11"
  python -m pip install "pywebview>=5.0" || echo "Note: pywebview optional — will open cleanly in Safari/Chrome."
else
  source "$VENV_DIR/bin/activate"
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "Launching METAPAINTER STUDIO MK.IV (first launch downloads SD-Turbo weights once)..."
exec python visionary_creativity/metapainter_desktop.py --lan --port 8769
