#!/usr/bin/env bash
set -euo pipefail
d="$1"
nohup bash load_build.sh "$d"
export LEAN_PATH="$d"
nohup lean -DwarningAsError=true -o "$d/SafeRemoval.olean" -c "$d/safe.c" SafeRemoval.lean
nohup lean -DwarningAsError=true ShiftAudit.lean > "$d/shift_axioms.txt"
nohup lean -DwarningAsError=true -c "$d/shift.c" ShiftMain.lean
nohup leanc -O2 -o "$d/shift" "$d/core.c" "$d/safe.c" "$d/shift.c"
