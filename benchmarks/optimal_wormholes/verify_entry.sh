#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-entry_replay}
mkdir -p "$out"
out=$(cd "$out" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
log="$out/verification.txt"
nohup lean --version > "$log" 2>&1
nohup bash build_entry.sh "$build" >> "$log" 2>&1
export LEAN_PATH="$build"
nohup lean -DwarningAsError=true EntryAudit.lean > "$out/axioms.txt" 2>&1
nohup python3 check_entry_audit.py "$out/axioms.txt" >> "$log" 2>&1
for name in examples fresh grid; do
  nohup "$build/entry" "$name" > "$out/$name.tsv" 2>> "$log"
  nohup "$build/entry" "$name" > "$build/$name.tsv" 2>> "$log"
  cmp "$build/$name.tsv" "$out/$name.tsv"
done
echo "All compiled runs identical" >> "$log"
nohup python3 check_entry.py "$out" >> "$log" 2>&1
cat "$log"
