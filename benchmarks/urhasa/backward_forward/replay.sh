#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../../.. && pwd)"
export PYTHONPATH="$root" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
lean Time.lean >"$tmp/proof.txt"
diff -u verification.txt "$tmp/proof.txt"
python -m unittest discover -s "$root/tests" -p test_backward_forward.py -v
python -m unittest discover -s "$root/tests" -p test_urhasa.py -v
python audit.py "$tmp/run1"
python audit.py "$tmp/run2"
diff -rq "$tmp/run1" "$tmp/run2"
diff -rq out "$tmp/run1"
echo 'Reproduced proofs, numerical results and all decisions.'
