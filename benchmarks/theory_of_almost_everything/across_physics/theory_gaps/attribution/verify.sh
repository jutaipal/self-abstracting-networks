#!/bin/sh
set -eu
cd "$(dirname "$0")"
LEAN=${LEAN:-lean}
"$LEAN" --version
for f in Attribution.lean Minimal.lean Boundary.lean
do
    "$LEAN" -DwarningAsError=true "$f"
done
