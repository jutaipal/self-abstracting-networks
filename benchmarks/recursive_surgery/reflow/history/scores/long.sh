#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
OUT="${OUT:-$HOME/mechanism-curves-64001}"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -u check_curves.py
"$PYTHON" -u curves.py --out "$OUT-smoke" --smoke --workers 1
"$PYTHON" -u curves.py --out "$OUT" --workers "${WORKERS:-8}" --seeds "${SEEDS:-128}"
"$PYTHON" - "$OUT" <<'PY'
import sys,zipfile
from pathlib import Path
root=Path(sys.argv[1])
with zipfile.ZipFile(root/'compact.tmp','w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in ('config.json','raw.tsv','summary.tsv','features.tsv'):
        z.write(root/name,name)
    for name in ('score.py','curves.py','long.sh','check_curves.py'):
        z.write(name)
(root/'compact.tmp').replace(root/'compact.zip')
print('For analysis send',root/'compact.zip')
PY
