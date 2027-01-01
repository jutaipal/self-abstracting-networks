#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${1:?supply an empty build directory}"
mkdir -p "$1"
build=$(cd "$1" && pwd)
if [[ -n "$(ls -A "$build")" ]]; then echo "Build directory must be empty" >&2; exit 1; fi
export LEAN_PATH="$build"
modules=(OptimalWormhole Synthesis Nested NestedDecoder NestedSearch NestedModel NestedOptimal NestedPayload NestedCounts StopBounds StopSearch StopProof SingleGame SingleFloor SingleBlock SingleController EntryFlat EntryCompile EntryBarrier EntryController EntryFocus EntryChoice EntryDecision DeepRoute DeepExact DeepPrice DeepGate DeepProof DeepEconomics ReuseBands ReusePass ReuseGate ReuseProof ReuseGrid)
for mod in "${modules[@]}"; do
  echo "Checking $mod.lean"
  nohup lean -DwarningAsError=true -o "$build/$mod.olean" -c "$build/$mod.c" "$mod.lean"
  nohup leanc -O2 -c "$build/$mod.c" -o "$build/$mod.o"
done
nohup leanc -o "$build/reuse" "$build"/*.o
