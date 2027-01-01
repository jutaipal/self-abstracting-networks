#!/usr/bin/env bash
# nohup bash replay.sh > replay.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
here_experiment=$PWD
cd ..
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
cp "$root"/san/hasa/{forecast,source_detector,crossed_response,stratified_response,innovation_response,topology}.py pinned/san/hasa/
export PYTHONPATH="$work/pinned:$here_experiment:$power:$here:$src:$power/refine"
cp "$power"/{original,fresh,nulls}.tsv .
nohup python -Werror::RuntimeWarning "$power/verify.py"
cmp verified.json "$power/verified.json"
(cd "$power/refine" && nohup sha256sum -c CHECKSUMS)
echo "3b9df6d089fb6a7ad13c296d593df1b4d51c8144b59fb44c1044b906bb5a1f2c  pinned/san/hasa/topology.py" | nohup sha256sum -c -
if [[ ${1:-} == --check-only ]]; then
    cp "$here_experiment"/{FRME,GALL2,ISCA}_{fresh,history}.tsv .
else
    nohup python -Werror::RuntimeWarning "$here_experiment/bench.py"
fi
for module in tally validation field_replay power_check; do
    echo "$module"
    nohup python -Werror::RuntimeWarning "$here_experiment/$module.py"
done
nohup python -Werror::RuntimeWarning "$here/followup.py"
cmp followup.json "$here/followup.json"
if [[ ${1:-} == --check-only ]]; then
    cp "$here_experiment"/{peeler.tsv,peel_scores.tsv,remaining.json} .
else
    nohup python -Werror::RuntimeWarning "$here_experiment/peel_full.py"
fi
nohup sha256sum -c "$here_experiment/CHECKSUMS"
