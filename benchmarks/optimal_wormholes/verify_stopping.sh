#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-stopping_replay}
mkdir -p "$out"
out=$(cd "$out" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
log="$out/verification.txt"
nohup lean --version > "$log" 2>&1
nohup bash build_stopping.sh "$build" >> "$log" 2>&1
export LEAN_PATH="$build"
nohup lean -DwarningAsError=true StopAudit.lean > "$out/axioms.txt" 2>&1
nohup python3 check_stopping_audit.py "$out/axioms.txt" >> "$log" 2>&1
nohup "$build/stopping" > "$out/examples.tsv" 2>> "$log"
nohup "$build/stopping" grid > "$out/grid.tsv" 2>> "$log"
nohup "$build/stopping" > "$build/examples.tsv" 2>> "$log"
nohup "$build/stopping" grid > "$build/grid.tsv" 2>> "$log"
for table in examples grid; do
  cmp "$build/$table.tsv" "$out/$table.tsv"
done
echo "Both compiled runs identical" >> "$log"
nohup python3 check_stopping.py "$out" >> "$log" 2>&1
cat "$log"
