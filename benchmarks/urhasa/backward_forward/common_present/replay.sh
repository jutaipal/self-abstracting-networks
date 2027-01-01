#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../../../.. && pwd)" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
  lean Present.lean
  lean Scales.lean
} >"$tmp/check.txt"
diff -u verification.txt "$tmp/check.txt"
if grep -E 'Classical.choice|sorryAx|warning:|error:' "$tmp/check.txt"; then
  exit 1
fi
test "$(grep -c "^'" "$tmp/check.txt")" = 48
for pass in one two; do
  python histories.py "$tmp/$pass"
  python scales.py "$tmp/$pass"
done
diff -rq "$tmp/one" "$tmp/two"
diff -rq out "$tmp/one"
echo "48 theorem checks passed. Both runs match the archived files."
