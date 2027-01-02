#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "${DATA_DIR:-$tmp/data}"
DATA_DIR=$(cd "${DATA_DIR:-$tmp/data}" && pwd)
export DATA_DIR LEAN_PATH="$tmp" PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEAN=${LEAN:-lean}
"$LEAN" --version
python3 -c 'import sys,numpy; print(sys.version.split()[0],numpy.__version__)'
(cd "$root" && sha256sum -c "$here/../finite_composition/INPUTS.sha256")
cd "$here"
for s in Walks Observer Minimum Catalogue
do
    "$LEAN" -DwarningAsError=true -o "$tmp/$s.olean" "$s.lean" >> "$tmp/proof.log"
done
cmp proof.log "$tmp/proof.log"
awk '/^theorem / {print $2}' Walks.lean Observer.lean Minimum.lean Catalogue.lean > "$tmp/expected"
cut -d"'" -f2 proof.log | cut -d. -f2 > "$tmp/actual"
cmp "$tmp/expected" "$tmp/actual"
test "$(wc -l < "$tmp/actual")" -eq 26
if grep -En 'sorryAx|native_decide|^axiom |\bsorry\b' proof.log Walks.lean Observer.lean Minimum.lean Catalogue.lean
then
    exit 1
fi
python3 - <<'PY'
import os, json, subprocess
from pathlib import Path
for name,url in json.loads(Path("sources.json").read_text()).items():
    dest = Path(os.environ["DATA_DIR"],name)
    if not dest.exists():
        data = subprocess.check_output(["curl","--fail","--silent","--show-error","--location",
                                       "--retry","2",url])
        with dest.open("xb") as f:
            f.write(data)
PY
(cd "$DATA_DIR" && sha256sum -c "$here/DATA.sha256")
cd "$tmp"
python3 "$here/design.py"
cmp design.json "$here/design.json"
diff -r certificates "$here/certificates"
python3 "$here/bench.py"
diff -r runs "$here/runs"
python3 "$here/spectra.py"
diff -r spectra "$here/spectra"
python3 "$here/global_fit.py"
diff -r global "$here/global"
python3 "$here/carbon.py"
cmp carbon.json "$here/carbon.json"
echo "26 Lean theorems checked. All design, simulation, spectral and global outputs reproduced."
