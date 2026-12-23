#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-python3}" SEEDS="${SEEDS:-128}" WORKERS="${WORKERS:-8}"
export OUT="${OUT:-$HOME/mechanism-curves-64001}"
echo 'Stage 1/2: independent release and two-hit controls'
"$PYTHON" -u shoulders.py --out "$OUT-shoulders" --seeds "$SEEDS" --workers "$WORKERS"
echo 'Stage 2/2: temporal networks'
bash long.sh
"$PYTHON" - "$OUT" <<'PY'
import sys,zipfile
from pathlib import Path
out=Path(sys.argv[1])
dest=Path(str(out)+'-combined.zip')
tmp=dest.with_suffix('.tmp')
with zipfile.ZipFile(tmp,'w') as z:
    for tag,root in [('shoulders',Path(str(out)+'-shoulders')),('temporal',out)]:
        z.write(root/'compact.zip',tag+'.zip')
tmp.replace(dest)
print('Return',dest)
PY
