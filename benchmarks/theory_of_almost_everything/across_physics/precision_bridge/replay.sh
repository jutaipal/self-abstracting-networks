#!/usr/bin/env bash
# From this folder, nohup bash replay.sh >check.log 2>&1
# Supply SAN_SOURCE=/path/to/pinned/checkout to work offline.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
pin=65ebd3ce548a2f71b6820e1cf6ae8c5597413342
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp"/{deps,expansion,precision_bridge}
while read -r hash p; do
    mkdir -p "$tmp/deps/$(dirname "$p")"
    if [[ -n "${SAN_SOURCE:-}" ]]; then
        cp "$SAN_SOURCE/$p" "$tmp/deps/$p"
    else
        curl --fail --silent --show-error --location --retry 2 \
            "https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/$pin/$p" -o "$tmp/deps/$p"
    fi
done < "$src/SAN.sha256"
(cd "$tmp/deps" && sha256sum --check "$src/SAN.sha256")
cp "$src"/{*.py,fermi.tsv} "$tmp/precision_bridge"
cp "$src"/../expansion/studies.tsv "$tmp/expansion"
cd "$tmp/precision_bridge"
sha256sum --check "$src/INPUTS.sha256"
export PYTHONPATH="$tmp/deps" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python generate.py
python predict.py
python observations.py
python programs.py
python joint.py
python audit.py | tee out/verification.txt
python conflict.py
python intervene.py
python verify_conflict.py | tee out/conflict_verification.txt
sha256sum --check "$src/OUTPUTS.sha256"
diff -qr "$src/out" out
echo "All outputs reproduced."
