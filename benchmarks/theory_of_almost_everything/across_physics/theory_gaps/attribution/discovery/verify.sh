#!/bin/sh
set -eu
cd "$(dirname "$0")"
LEAN=${LEAN:-lean}
"$LEAN" --version
for file in Limits.lean Recovery.lean
do
    "$LEAN" -DwarningAsError=true "$file"
done
