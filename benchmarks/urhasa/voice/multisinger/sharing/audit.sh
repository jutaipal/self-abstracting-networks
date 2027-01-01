#!/usr/bin/env bash
# After replay.sh. Third argument is Three-voices.wav from multisinger/preview.py.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
base=benchmarks/urhasa/voice/multisinger/sharing
package=benchmarks.urhasa.voice.multisinger.sharing
nohup python -m "$package.audit" "$1" "$2" "$3" > "$2/audit.log" 2>&1
nohup python -m "$package.joint" "$2" > "$2/joint.json" 2>"$2/joint.log"
for f in audit audit-key joint; do cmp "$base/$f.json" "$2/$f.json"; done
echo "Reproduced counterfactuals and 70 audition checks"
nohup python -m "$package.check_audio" "$2" > "$2/check.json" 2>"$2/check.log"
cmp "$base/check.json" "$2/check.json"
