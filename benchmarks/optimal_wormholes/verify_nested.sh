#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-nested_replay}
mkdir -p "$out"
out=$(cd "$out" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
nohup lean --version > "$out/verification.txt" 2>&1
nohup bash build_nested.sh "$build" >> "$out/verification.txt" 2>&1
export LEAN_PATH="$build"
nohup lean -DwarningAsError=true NestedAudit.lean > "$out/axioms.txt" 2>&1
nohup python3 check_nested_audit.py "$out/axioms.txt" >> "$out/verification.txt" 2>&1
nohup "$build/nested" > "$out/examples.tsv" 2>> "$out/verification.txt"
nohup "$build/nested" grid > "$out/grid.tsv" 2>> "$out/verification.txt"
nohup python3 check_nested.py "$out" >> "$out/verification.txt" 2>&1
cat "$out/verification.txt"
