#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-wave_replay}
exe=${2:-reuse_build/reuse}
nohup python3 wave_alignment.py make "$out"
nohup "$exe" wave "$out/alignment.tsv" > "$out/alignment_decisions.tsv"
nohup python3 wave_alignment.py check "$out" > "$out/alignment_check.txt"
cat "$out/alignment_check.txt"
