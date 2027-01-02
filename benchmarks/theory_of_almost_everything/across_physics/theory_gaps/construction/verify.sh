#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "${DATA_DIR:-$tmp/input}"
DATA_DIR=$(cd "${DATA_DIR:-$tmp/input}" && pwd)
export DATA_DIR LEAN_PATH="$tmp" PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEAN=${LEAN:-lean}
"$LEAN" --version
python3 -c 'import sys,numpy,scipy,h5py;print(sys.version.split()[0],numpy.__version__,scipy.__version__,h5py.__version__)'
(cd "$root" && sha256sum -c "$here/../finite_composition/INPUTS.sha256")
cd "$here"
sha256sum -c INPUTS.sha256
(cd ../carriers && "$LEAN" -DwarningAsError=true -o "$tmp/Information.olean" Information.lean > "$tmp/carrier.log")
for s in Account Channel Propagation
do
    "$LEAN" -DwarningAsError=true -o "$tmp/$s.olean" "$s.lean" >> "$tmp/proof.log"
done
cmp proof.log "$tmp/proof.log"
awk '/^theorem / {print $2}' Account.lean Channel.lean Propagation.lean > "$tmp/expected"
cut -d"'" -f2 proof.log | cut -d. -f2 > "$tmp/actual"
cmp "$tmp/expected" "$tmp/actual"
test "$(wc -l < "$tmp/actual")" -eq 21
if grep -En 'sorryAx|native_decide|^axiom |\bsorry\b' "$tmp/carrier.log" proof.log Account.lean Channel.lean Propagation.lean
then
    exit 1
fi
python3 - <<'PY'
import os,json,subprocess
from pathlib import Path
for name,url in json.loads(Path("sources.json").read_text()).items():
    dest = Path(os.environ["DATA_DIR"],name)
    if not dest.exists():
        data = subprocess.check_output(["curl","--fail","--silent","--show-error","--location",
                                       "--retry","2",url])
        with dest.open("xb") as f:
            f.write(data)
PY
(cd "$DATA_DIR" && sha256sum -c "$here/GW.sha256")
cd "$tmp"
for s in lines unlabelled meter clock history
do
    python3 "$here/$s.py"
done
diff -r results "$here/results"
echo "21 new theorems checked. All reference, communication and timing results reproduced."
