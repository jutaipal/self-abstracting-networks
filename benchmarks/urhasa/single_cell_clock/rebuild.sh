#!/usr/bin/env bash
# Optional full reconstruction. Run via nohup from the repository root.
# ~3.2 GB of compressed public data plus ~0.5 GB temporary arrays.
set -euo pipefail
d=benchmarks/urhasa/single_cell_clock
w=${1:?supply scratch directory}
mkdir -p "$w"
url=https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl/GSM4150378_sciPlex3
prefix=${url}_A549_MCF7_K562_screen
fetch() {
    if ! test -s "$w/$2"; then
        curl --fail --show-error --location --retry 3 "$1" -o "$w/$2.partial"
        mv "$w/$2.partial" "$w/$2"
    fi
}
fetch "${url}_pData.txt.gz" sciPlex3_pData.txt.gz
fetch "${prefix}_cell.annotations.txt.gz" cell.txt.gz
fetch "${prefix}_gene.annotations.txt.gz" gene.txt.gz
fetch "${prefix}_UMI.count.matrix.gz" matrix.gz
(cd "$w"; sha256sum -c -) < "$d/sources.sha256"
python3 "$d/metadata.py" "$w"
gcc -std=c11 -O3 -Wall -Wextra -Werror "$d/aggregate.c" -o "$w/aggregate"
(cd "$w"; gzip -dc matrix.gz | ./aggregate)
python3 "$d/pack.py" "$w" "$w/reconstructed"
for f in blocks.tsv genes.tsv; do cmp "$d/data/$f" "$w/reconstructed/$f"; done
python3 - "$d/data/panel.npz" "$w/reconstructed/panel.npz" <<'PY'
import numpy as np, sys
a,b=map(np.load,sys.argv[1:])
assert set(a)==set(b) and all(np.array_equal(a[k],b[k]) for k in a)
print("Matched all counts, detected-cell totals and training panels.")
PY
