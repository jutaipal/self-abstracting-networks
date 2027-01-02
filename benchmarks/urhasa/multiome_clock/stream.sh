#!/usr/bin/env bash
set -euo pipefail
d=benchmarks/urhasa/multiome_clock
w=${1:?pass input directory}
gcc -std=c11 -Wall -Wextra -Werror -O3 "$d/stream.c" -o "$w/stream"
cd "$w"
python3 - <<'PY'
import gzip
a=gzip.open('ms_barcodes.tsv.gz','rt').read().splitlines()
assert len(a)==len(set(a))==81059
b=bytes(int(x.rsplit('-',1)[1]) for x in a)
assert set(b)==set(range(1,9))
open('ms.lib','wb').write(b)
PY
gzip -dc ms_matrix.mtx.gz | ./stream
