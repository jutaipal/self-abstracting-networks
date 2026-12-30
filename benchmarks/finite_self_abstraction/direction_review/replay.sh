#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
pin=c4ca191ef3b86add1bfc7e8c6cab31ffcfa13a55
if [ "${1:-}" = dce7844 ]; then pin=dce78443a7249a0acee541837149cb6d5dc1976b; fi
tmp=$(mktemp -d)
echo "Replay directory retained at $tmp"
git -C "$repo" archive "$pin" -- san tests/test_experimental_direction_head.py | tar -x -C "$tmp"
cp "$here/audit.py" "$here/null_projection.py" "$tmp/"
cd "$tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
nohup python3 audit.py >summary.json 2>audit.err || { cat audit.err >&2; exit 1; }
cat summary.json
cmp "$here/summary.json" summary.json
cmp "$here/trials.csv" trials.csv
if [ "$pin" = dce78443a7249a0acee541837149cb6d5dc1976b ]; then
    nohup python3 null_projection.py >null.log 2>null.err || { cat null.err >&2; exit 1; }
    cat null.log
    cmp "$here/null_projection.csv" null_projection.csv
fi
