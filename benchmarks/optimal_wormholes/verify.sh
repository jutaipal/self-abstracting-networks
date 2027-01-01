#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-replay}
mkdir -p "$out"
out=$(cd "$out" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
export LEAN_PATH="$build"
nohup lean --version > "$out/verification.txt" 2>&1
for module in OptimalWormhole Synthesis Deployment Counterfactual Examples PriceLimit; do
  echo "Check $module.lean with warnings fatal" >> "$out/verification.txt"
  nohup lean -DwarningAsError=true -o "$build/$module.olean" "$module.lean" >> "$out/verification.txt" 2>&1
done
nohup lean -DwarningAsError=true Audit.lean > "$out/axioms.txt" 2>&1
nohup lean -DwarningAsError=true --run Grid.lean > "$out/grid.csv" 2> "$out/grid.stderr" || {
    cat "$out/grid.stderr" >&2
    exit 1
}
test ! -s "$out/grid.stderr" || { cat "$out/grid.stderr" >&2; exit 1; }
nohup python3 check_grid.py "$out/grid.csv" >> "$out/verification.txt" 2>&1
nohup python3 check_audit.py "$out/axioms.txt" >> "$out/verification.txt" 2>&1
cat "$out/verification.txt"
