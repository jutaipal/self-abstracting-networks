#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
echo "=== Starting HYPERTONE STUDIO DESKTOP (macOS) ==="
python3 hypertone_app/desktop/hypertone_desktop.py
