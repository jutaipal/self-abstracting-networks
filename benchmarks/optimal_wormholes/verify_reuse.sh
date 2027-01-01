#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-reuse_replay}
mkdir -p "$out"
out=$(cd "$out" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
log="$out/verification.txt"
nohup lean --version > "$log" 2>&1
nohup bash build_reuse.sh "$build" >> "$log" 2>&1
export LEAN_PATH="$build"
nohup lean -DwarningAsError=true ReuseAudit.lean > "$out/axioms.txt" 2>&1
nohup python3 check_reuse_audit.py "$out/axioms.txt" >> "$log" 2>&1
for name in examples fresh grid challenge; do
  nohup "$build/reuse" "$name" > "$out/$name.tsv" 2>> "$log"
  nohup "$build/reuse" "$name" > "$build/$name.tsv" 2>> "$log"
  cmp "$build/$name.tsv" "$out/$name.tsv"
done
echo "All compiled runs identical" >> "$log"
nohup python3 check_reuse.py "$out" >> "$log" 2>&1
cat "$log"
