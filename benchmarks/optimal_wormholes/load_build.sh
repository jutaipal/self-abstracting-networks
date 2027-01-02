#!/usr/bin/env bash
# Use an out-of-tree build to preserve the proof sources.
set -euo pipefail
d="$1"
mkdir -p "$d"
export LEAN_PATH="$d"
nohup lean -DwarningAsError=true -o "$d/DiscoveryExecution.olean" -c "$d/core.c" DiscoveryExecution.lean
nohup lean -DwarningAsError=true LoadAudit.lean > "$d/dependencies.txt"
nohup lean -DwarningAsError=true -c "$d/main.c" LoadMain.lean
nohup leanc -O2 -o "$d/route" "$d/core.c" "$d/main.c"
