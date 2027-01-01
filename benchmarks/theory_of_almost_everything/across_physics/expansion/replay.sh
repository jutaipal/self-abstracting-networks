#!/usr/bin/env bash
# Rebuild in a fresh directory. No changes to the original datasets or scores.
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
export PYTHONPATH="$here:$here/..:$here/../..:$here/../../deps"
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
case "${1:-snapshot}" in
    snapshot) ;;
    raw)
        mkdir raw
        cp "$here/sources.tsv" .
        while read -r f url;do
            if [[ -f "$here/raw/$f" ]];then
                cp "$here/raw/$f" raw/
            else
                curl -fsSL --retry 2 "$url" -o "raw/$f"
            fi
        done < <(tail -n +2 "$here/sources.tsv")
        sha256sum -c "$here/INPUTS.sha256"
        python "$here/collect.py"
        cmp sample.json.gz "$here/sample.json.gz" ;;
    *) echo "Choose snapshot or raw" >&2;exit 1;;
esac
for script in lab extend sharing stars unified; do
    python "$here/$script.py"
done
python "$here/audit.py" >results/verification.txt
for f in "$here"/results/*;do cmp "$f" "results/$(basename "$f")";done
python "$here/unified.py" --decode >decoded.tsv
test "$(wc -l <decoded.tsv)" -eq 12664
cat results/verification.txt
echo "All archive files matched"
