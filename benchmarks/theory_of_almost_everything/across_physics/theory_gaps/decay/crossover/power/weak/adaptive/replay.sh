#!/usr/bin/env bash
# nohup bash replay.sh > replay.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
here_experiment=$PWD
cd ../..
power=$PWD
here=$(cd .. && pwd)
src=$(cd ../.. && pwd)
root=$(cd "$src"/../../../../.. && pwd)
export IRON=$(realpath -m "${IRON:-$here/iron}")
export PINNED=$(realpath -m "${PINNED:-$src/pinned}")
work=$(mktemp -d "$here_experiment/replay.XXXXXXXX")
echo "Replay directory $work"
cd "$work"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# Only the seven pinned SAN dependencies are needed from the prior benchmark.
nohup python - "$src/sources.json" <<'PY'
import hashlib, json, os, pathlib, sys, urllib.request
for repo, commit, path, dest, digest in json.loads(pathlib.Path(sys.argv[1]).read_text()):
    if not dest.startswith("pinned/san/"):
        continue
    out=pathlib.Path(dest)
    cache=pathlib.Path(os.environ["PINNED"])/path
    if cache.exists():
        data=cache.read_bytes()
    else:
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{commit}/{path}",timeout=60) as r:
            data=r.read()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError(path)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_bytes(data)
PY
cp "$root"/san/hasa/{forecast,source_detector,crossed_response,stratified_response,innovation_response,topology,serial_topology,peeler_response}.py pinned/san/hasa/
export PYTHONPATH="$work/pinned:$here_experiment:$power/weak:$power:$here:$src:$power/refine"
(cd "$power/refine" && nohup sha256sum -c CHECKSUMS)
nohup python - "$power" "$here" <<'PY'
import hashlib, pathlib, sys
power,here = map(pathlib.Path,sys.argv[1:])
for line in (power/"weak/CHECKSUMS").read_text().splitlines():
    digest,name = line.split()
    f = (here if name=="followup.json" else power/"weak")/name
    if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
        raise ValueError(f)
PY
echo "3b9df6d089fb6a7ad13c296d593df1b4d51c8144b59fb44c1044b906bb5a1f2c  pinned/san/hasa/topology.py" | nohup sha256sum -c -
if [[ ${1:-} == --check-only ]]; then
    cp "$here_experiment"/{FRME,GALL2,ISCA}_{older,archive,fresh}.tsv .
else
    nohup python -u -Werror::RuntimeWarning "$here_experiment/run_panels.py"
    nohup python -u -Werror::RuntimeWarning "$here_experiment/older.py"
fi
for module in score_panels generic_check ablate_serial audit_panels; do
    echo "$module"
    nohup python -u -Werror::RuntimeWarning "$here_experiment/$module.py"
done
nohup sha256sum -c "$here_experiment/CHECKSUMS"
