#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
lean Succession.lean > "$tmp/verification.txt"
diff -u verification.txt "$tmp/verification.txt"
[[ $(grep -c "^'" "$tmp/verification.txt") == 35 ]]
if grep -E 'sorryAx|Classical.choice|warning:|error:' "$tmp/verification.txt"; then exit 1; fi
python audit.py "$tmp/first"
python audit.py "$tmp/second"
diff -rq "$tmp/first" "$tmp/second"
diff -rq out "$tmp/first"
python - <<'PY'
import csv
from audit import decode
with open('out/scores.tsv') as fp:
    rows = list(csv.DictReader(fp,delimiter='\t'))
assert len(rows) == 672
by_key = {(r['kind'],r['language'],r['seed']):r for r in rows}
for r in rows:
    bag = frozenset(map(int, r['bag'].split()))
    obs = decode(r['packet'], r['language'])
    assert frozenset(obs)==bag and len(r['packet'])==int(r['total'])
    if r['kind']=='uniform':
        opposite = by_key['opposite_truth',r['language'],r['seed']]
        assert r['packet']==opposite['packet']
        if r['language']=='boundary':
            assert int(r['identified_correct']) and int(opposite['identified_wrong'])
    if r['kind']=='uniform_null':
        assert r['status']=='no_gain'
print('Verified all stored packets, mirrored controls and independent fixed-seed replays.')
PY
