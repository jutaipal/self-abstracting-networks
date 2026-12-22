#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stage=${1:-pilot}
case "$stage" in smoke) seeds=1;; pilot) seeds=8;; long) seeds=128;; *) echo 'Use smoke, pilot or long'; exit 2;; esac
root=${TRACK_HOME:-"$HOME/two-tracks-$stage"}
mkdir -p "$root"
exec 8>"$root/run.lock"
flock -n 8 || { echo 'Already running'; exit 1; }
export PWM500_HOME=${PWM500_HOME:-"$HOME/pwm500-runs"}
export PYTHON=${PWM500_PYTHON:-"$PWM500_HOME/venv/bin/python"}
export REVISION_HOME=${REVISION_HOME:-"$root/sequence"} OUT=${OUT:-"$root/toy"}
export SEEDS="$seeds" WORKERS=${WORKERS:-8}
echo "PWM500 $stage"
bash pwm500/revision/launch.sh "$stage"
"$PYTHON" -u pwm500/revision/audit.py "$REVISION_HOME/$stage"
echo "Toy models, $SEEDS seeds"
bash recursive_surgery/reflow/history/scores/combined.sh
"$PYTHON" - "$root" "$REVISION_HOME/$stage/compact.zip" "$OUT-combined.zip" <<'PY'
import sys,zipfile
from pathlib import Path
out=Path(sys.argv[1])/'two_tracks.zip'
tmp=out.with_suffix('.tmp')
with zipfile.ZipFile(tmp,'w') as archive:
    for path,name in zip(sys.argv[2:],['pwm500.zip','toy.zip']):
        with zipfile.ZipFile(path) as source:
            if source.testzip() is not None: raise ValueError(path)
        archive.write(path,name)
tmp.replace(out)
print('Completed. Return',out)
PY
