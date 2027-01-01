#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build=$(cd "${1:?supply build directory}" && pwd)
export LEAN_PATH="$build"
for name in ReuseDeploy ReuseTime; do
  nohup lean -DwarningAsError=true -o "$build/$name.olean" -c "$build/$name.c" "$name.lean"
  nohup leanc -O2 -c "$build/$name.c" -o "$build/$name.o"
done
nohup lean -DwarningAsError=true DeployAudit.lean > "$build/deploy_axioms.txt"
cat "$build/deploy_axioms.txt"
if grep -E 'sorryAx|nativeDecide|ofReduceBool' "$build/deploy_axioms.txt"; then exit 1; fi
objects=()
for f in "$build"/*.o; do
  if [[ "$f" != "$build/ReuseGrid.o" && "$f" != "$build/WaveDecode.o" && "$f" != "$build/ReuseTime.o" ]]; then objects+=("$f"); fi
done
nohup leanc -o "$build/timing" "$build/ReuseTime.o" "${objects[@]}"
