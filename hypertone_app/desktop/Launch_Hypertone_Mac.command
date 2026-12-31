#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
echo "=== Starting HYPERTONE STUDIO DESKTOP (macOS) ==="
if [ ! -d ".venv" ]; then
  echo "First run: creating local .venv & installing core audio dependencies..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install numpy scipy soundfile
  .venv/bin/python -m pip install pywebview sounddevice mido python-rtmidi || true
fi
exec .venv/bin/python hypertone_app/desktop/hypertone_desktop.py
