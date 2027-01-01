#!/bin/sh
set -eu
cd "$(dirname "$0")"
LEAN=${LEAN:-lean}
"$LEAN" --version
for file in Universes.lean Observer.lean Prediction.lean TestsOfExplanation.lean Measurements.lean
do
    echo "$file"
    "$LEAN" -DwarningAsError=true "$file"
done
