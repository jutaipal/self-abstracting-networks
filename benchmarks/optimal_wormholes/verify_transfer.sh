#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build=$(cd "${1:-reuse_build}" && pwd)
out=${2:-wave_replay}
export LEAN_PATH="$build"
objects=()
for f in "$build"/*.o; do
  case "$f" in */ReuseGrid.o|*/ReuseTime.o|*/WaveDecode.o) continue;; esac
  objects+=("$f")
done
nohup lean -DwarningAsError=true -o "$build/WaveDecode.olean" -c "$build/WaveDecode.c" WaveDecode.lean
nohup leanc -O2 -c "$build/WaveDecode.c" -o "$build/WaveDecode.o"
nohup leanc -o "$build/decode" "$build/WaveDecode.o" "${objects[@]}"
nohup "$build/decode" "$out/blocks.tsv" > "$out/decoded.tsv"
nohup python3 check_transfer.py "$out" > "$out/transfer_check.txt"
cat "$out/transfer_check.txt"
