#!/usr/bin/env bash
# Run from a checkout on the research branch. Only pinned dependencies are downloaded.
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
export PYTHONPATH="$here:$here/..:$here/../expansion:$here/../..:$here/../../deps"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
(
    cd ../..
    mkdir -p deps/san/{hasa,guards}
    for f in san/hasa/director.py san/guards/kraft.py; do
        if [[ ! -f "deps/$f" ]]; then
            curl -fsSL --retry 2 "https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/193c2b07de6fbcbedda903d23b53f975a0735b89/$f" -o "deps/$f.tmp"
            mv "deps/$f.tmp" "deps/$f"
        fi
    done
    sha256sum -c <(grep ' deps/' INPUTS.sha256)
    touch deps/san/{,hasa/,guards/}__init__.py
)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir results
python3 "$here/continuous.py"
python3 "$here/action.py"
for f in "$here"/theory/*; do cmp "$f" "theory/${f##*/}"; done
case "${1:-snapshot}" in
    snapshot) cp "$here"/results/*menu.json.gz results/ ;;
    raw) python3 "$here/emit.py" ;;
    *) echo 'Choose snapshot or raw' >&2; exit 2 ;;
esac
python3 "$here/select_mdl.py"
python3 "$here/audit.py" | tee results/verification.txt
python3 "$here/archive.py"
for f in "$here"/results/*; do
    [[ -f "$f" ]] || continue
    cmp "$f" "results/${f##*/}"
done
echo 'All stored results matched.'
