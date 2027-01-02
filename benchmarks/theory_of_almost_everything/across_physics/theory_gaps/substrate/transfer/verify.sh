#!/bin/sh
# From an unmodified checkout. Point to the CSV directory at the pinned commit.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../../.." && pwd)
input=$(cd "${1:?Pass the upstream data/csv directory}" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONPATH="$root" LEAN_PATH="$tmp" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
(cd "$here/../../carriers" && lean -DwarningAsError=true -o "$tmp/Information.olean" Information.lean > "$tmp/dep")
cd "$here"
lean -DwarningAsError=true -o "$tmp/Transfer.olean" Transfer.lean > "$tmp/base"
lean -DwarningAsError=true Widths.lean > "$tmp/numeric"
cmp proof.log "$tmp/base"
cmp widths.log "$tmp/numeric"
if grep -E 'sorryAx|native_decide|^axiom ' Transfer.lean Widths.lean "$tmp/base" "$tmp/numeric"; then exit 1; fi
mkdir "$tmp/out"
python3 train.py "$input" "$tmp/out"
python3 evaluate.py "$input" "$tmp/out"
python3 audit.py "$input" "$tmp/out"
diff -qr results "$tmp/out"
printf '%s\n' 'Verified all input blobs, Lean statements, costs, nested policies and byte-for-byte replay.'
