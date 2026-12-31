#!/bin/bash
# Double-click on macOS (Apple Silicon M1/M2/M3/M4 MPS or Intel) to launch METAPAINTER STUDIO MK.III
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="$REPO_ROOT/.venv-metapainter"
echo "=== METAPAINTER STUDIO MK.III (macOS Desktop + iPhone/Android Wi-Fi Pairing) ==="

if [ ! -d "$VENV_DIR" ]; then
  echo "[1/2] Creating isolated Python virtual environment in .venv-metapainter..."
  python3 -m venv "$VENV_DIR"
  source "$VENV_DIR/bin/activate"
  python3 -m pip install --upgrade pip
  echo "[2/2] Installing PyTorch (Apple Silicon MPS), Diffusers, and native WebKit desktop window..."
  python3 -m pip install torch diffusers transformers accelerate pillow numpy scipy pywebview
else
  source "$VENV_DIR/bin/activate"
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

echo "Launching METAPAINTER STUDIO MK.III (first launch downloads SD-Turbo weights once)..."
exec python3 visionary_creativity/metapainter_desktop.py --lan --port 8769
