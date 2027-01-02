#!/bin/sh
# Run with nohup in this folder. Temporary patched export, no checkout edits.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export DATA_DIR=${DATA_DIR:-"$tmp/data"}
mkdir -p "$DATA_DIR"
DATA_DIR=$(cd "$DATA_DIR" && pwd)
export DATA_DIR
cd "$here"
python3 - <<'PY'
import json, os, sys, subprocess
from pathlib import Path
import numpy, scipy, h5py
print(sys.version.split()[0],numpy.__version__,scipy.__version__,h5py.__version__)
for spec in ["sources.json","extras.json"]:
    for name,url in json.loads(Path(spec).read_text()).items():
        path = Path(os.environ["DATA_DIR"])/name
        if not path.exists():
            subprocess.run(["curl","-fsSL","--retry","2",url,"-o",str(path)],check=True)
PY
(cd "$DATA_DIR" && sha256sum -c "$here/DATA.sha256" && sha256sum -c "$here/EXTRA.sha256")
(cd "$root" && sha256sum -c "$here/../finite_composition/INPUTS.sha256")
"${LEAN:-lean}" --version
"${LEAN:-lean}" -DwarningAsError=true Rectangle.lean > "$tmp/proof.log" 2>&1 || {
    cat "$tmp/proof.log"; exit 1
}
cmp proof.log "$tmp/proof.log"
if grep -Eq 'sorryAx|native_decide|^axiom ' Rectangle.lean proof.log; then exit 1; fi

cd "$tmp"
export PYTHONPATH="$root"
python3 "$here/design.py"
cmp design.json "$here/design.json"
cmp ranges.json "$here/ranges.json"
python3 "$here/evaluate.py"
diff -r "$here/out" out
python3 "$here/followup.py"
diff -r "$here/extra" extra
echo "Lean, designer and matched quartets reproduced."
src=$tmp/snapshot
rev=eed160f73c2454f7bbf5bfb8f85bf1d212c4536a
while read -r hash file; do
    mkdir -p "$src/$(dirname "$file")"
    if [ -n "${GEMINI_SOURCE:-}" ]; then
        cp "$GEMINI_SOURCE/$file" "$src/$file"
    else
        git -C "$root" show "$rev:$file" > "$src/$file"
    fi
done < "$here/TREE.sha256"
cd "$src"
sha256sum -c --quiet "$here/TREE.sha256"
sha256sum -c "$here/SOURCES.sha256"
git apply --check "$here/gemini.patch"
git apply "$here/gemini.patch"
export PYTHONPATH="$src:$src/benchmarks/astro_blackbox_discovery"
python3 -m unittest discover -s tests -v
cd benchmarks/astro_blackbox_discovery
for file in run_synthetic_qm_gravity_check.py run_astro_discovery.py run_multiscale_cross_rep_scan.py
do
    python3 "$file" > "$tmp/$file.log" 2>&1 || { tail -25 "$tmp/$file.log"; exit 1; }
done
python3 -u "$here/controls.py"
python3 - "$here/replay" <<'PY'
from pathlib import Path
import sys, re
old = Path(sys.argv[1])
new = Path("results")
assert sorted(x.name for x in old.iterdir()) == sorted(x.name for x in new.iterdir())
def normalized(path):
    data = path.read_bytes()
    if path.name == "astro_blackbox_discovery_results.json":
        # Adviser protocol assigns UUID4 identifiers independently of the seed.
        data,n = re.subn(b"advice_id='adv_[0-9a-f]{10}'",b"advice_id='adv_<uuid>'",data)
        assert n == 7
    return data
for p in old.iterdir():
    if normalized(p) != normalized(new/p.name):
        raise ValueError("Result mismatch in "+p.name)
PY
echo "Patched results reproduced byte for byte after masking seven adviser UUIDs."
