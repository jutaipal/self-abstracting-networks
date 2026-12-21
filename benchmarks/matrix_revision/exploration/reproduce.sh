#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash reproduce.sh output_directory [demo_train.txt]" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
if [[ $# -eq 2 ]]; then demo="$(realpath "$2")"; fi
mkdir -p "$1"
out="$(cd "$1" && pwd)"
if [[ "$out" == "$here" ]]; then echo "Use a separate output directory" >&2; exit 2; fi
cd "$here"
python -m unittest -q test_explore
(cd .. && python -m unittest -q test_fog)
(cd ../credit && python -m unittest -q test_credit)
cd "$out"
python -u "$here/pilot.py" confirm --workers 4
python "$here/analyse.py" confirm
python -u "$here/sensitivity.py"
python -u "$here/rescue.py"
python "$here/limit.py" > limit.tsv
inputs=(confirm/confirm.zip confirm/*.tsv rescue/*.tsv limit.tsv)
if [[ -n "${demo:-}" ]]; then
    python -u "$here/transfer.py" "$demo"
    python -u "$here/null_check.py" "$demo" yeast
    inputs+=(yeast/*.tsv yeast/*.gz yeast/manifest.json)
fi
python - "${inputs[@]}" <<'PY'
from pathlib import Path
import sys,zipfile
dest=Path("exploration_results.zip")
with zipfile.ZipFile(dest.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as archive:
    for p in sys.argv[1:]: archive.write(p)
with zipfile.ZipFile(dest.with_suffix(".tmp")) as archive:
    if archive.testzip() is not None:raise ValueError("ZIP integrity failed")
dest.with_suffix(".tmp").replace(dest)
print(dest.resolve())
PY
