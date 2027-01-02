#!/usr/bin/env bash
# Start from the repository root with three absolute paths. See README.md for input preparation.
set -euo pipefail
p="$PWD/benchmarks/connectome_mdl"
f="$p/pathways/flight"
m="$f/discovery/matched"
export PYTHONPATH="$PWD:$p:$p/tour:$p/responses:$p/pathways:$f:$f/discovery:$m:$m/trace:$m/trace/blind"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
raw="${1:?raw feather and Caltech inputs}"
cornell="${2:?path to Cornell dat}"
work="${3:?flight output folder}"
cd "$m/trace/blind/flight"
out="$work/results"
mkdir -p "$work" "$out" "$work/caltech"
nohup python acquire_flight.py "$work"
nohup python data.py "$work"
nohup python prepare_angles.py "$work" "$out"
nohup python census.py "$raw" "$out"
nohup python decoder.py "$work" "$out"
nohup python six_transfer.py "$cornell" "$out"
nohup python resolution.py "$out"
nohup python ../../measures.py "$raw" "$work/caltech"
# Invoke only the completed neural/wing stage. Independent altitude fit pending CONN-R08.
nohup python -c 'from pathlib import Path;from stages import visual;import sys;visual(*map(Path,sys.argv[1:]))' "$work/caltech" "$out"
nohup python audit_checks.py "$out"
nohup python - "$out" <<'PY'
import json,hashlib,sys
from pathlib import Path
ref=json.loads(Path('audit.json').read_text())
checks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(sys.argv[1]).glob('*') if p.name in ref}
assert len(checks)>=20 and all(ref[k]==v for k,v in checks.items())
print('verified',len(checks),'result files')
PY
nohup python brief_evidence.py "$work/Flight-evidence.pdf"
