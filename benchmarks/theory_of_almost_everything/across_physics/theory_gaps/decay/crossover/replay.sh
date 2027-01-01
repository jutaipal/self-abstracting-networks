#!/usr/bin/env bash
# nohup bash replay.sh > replay.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
src=$(cd .. && pwd)
root=$(cd "$src"/../../../../.. && pwd)
export IRON=$(realpath -m "${IRON:-$here/iron}")
export PINNED=$(realpath -m "${PINNED:-$src/pinned}")
work=$(mktemp -d "$here/replay.XXXXXXXX")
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
cp "$root"/san/hasa/{forecast,source_detector}.py pinned/san/hasa/
export PYTHONPATH="$work/pinned:$here:$src"
for module in iron transfer followup controls support; do
    nohup python -Werror::RuntimeWarning "$here/$module.py"
done
nohup sha256sum -c "$here/CHECKSUMS"
