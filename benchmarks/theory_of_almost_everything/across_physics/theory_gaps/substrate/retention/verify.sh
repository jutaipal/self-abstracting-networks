#!/bin/sh
# Run from the checkout with the pinned cleaned_data directory as argument.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../../.." && pwd)
input=$(cd "${1:?Pass the directory containing the 45 recordings}" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONPATH="$root" LEAN_PATH="$tmp" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
(cd "$input" && sha256sum -c "$here/inputs.sha256" > "$tmp/checks")
(cd "$here/../../carriers" && lean -DwarningAsError=true -o "$tmp/Information.olean" Information.lean > "$tmp/dep")
cd "$here"
lean -DwarningAsError=true -o "$tmp/Retention.olean" Retention.lean > "$tmp/lean"
lean -DwarningAsError=true Minimum.lean >> "$tmp/lean"
cmp proof.log "$tmp/lean"
if grep -E 'sorryAx|native_decide|^axiom ' Retention.lean Minimum.lean "$tmp/lean"; then exit 1; fi
mkdir "$tmp/out"
python3 train.py "$input" "$tmp/out"
python3 evaluate.py "$input" "$tmp/out"
python3 audit.py "$input" "$tmp/out"
diff -qr results "$tmp/out"
printf '%s\n' 'Verified recording hashes, Lean proofs, certificates, predictions and byte-identical results.'
