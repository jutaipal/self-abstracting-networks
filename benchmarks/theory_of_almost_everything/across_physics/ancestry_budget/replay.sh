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
mkdir -p inputs
while IFS=$'\t' read -r name repo ref file bytes digest; do
    if [[ -z "$name" || "$name" == name ]]; then continue; fi
    if [[ ! -e "inputs/$name" ]]; then
        curl -fsSL --retry 2 "https://raw.githubusercontent.com/$repo/$ref/$file" -o "inputs/$name.tmp"
        mv "inputs/$name.tmp" "inputs/$name"
    fi
    echo "$digest  inputs/$name" | sha256sum -c -
done <sources.tsv
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/columns"
cd "$tmp"
g++ -Wall -Wextra -std=c++17 -O3 -fPIC -shared "$here/archive.cpp" -o archive.so
if [[ -n "${REUSE_VERIFIED_CACHE:-}" ]]; then
    cp "$REUSE_VERIFIED_CACHE/"{packets.bin,info.jsonl} .
else
    python -u "$here/measure.py"
fi
sha256sum -c "$here/out/cache.sha256"
python "$here/direct.py"
python "$here/shells.py"
python "$here/reverse.py"
python "$here/verify.py" plain >out/streams.tsv
(
    cd columns
    g++ -Wall -Wextra -std=c++17 -O3 -DKNOWN_COLUMNS -fPIC -shared "$here/archive.cpp" -o archive.so
    python "$here/columns.py" ../info.jsonl
    cmp out/rules.json ../out/rules.json
    cp out/{column_records.tsv.gz,columns.tsv} ../out/
    python "$here/verify.py" columns >>../out/streams.tsv
)
python "$here/infer.py"
(cd "$here"; lean Replay.lean) >out/verification.txt
sha256sum packets.bin info.jsonl >out/cache.sha256
diff -rq out "$here/out"
if [[ -n "${SAVE_STREAMS:-}" ]]; then
    mkdir "$SAVE_STREAMS"
    cp ENm00{1,2}.arc columns/*.arc "$SAVE_STREAMS/"
fi
echo 'All reference counts, decisions and round trips reproduced.'
