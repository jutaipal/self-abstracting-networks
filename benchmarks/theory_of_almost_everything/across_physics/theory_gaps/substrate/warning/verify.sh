#!/bin/sh
# Pass the pinned Kael checkout and the HMP Walk directory.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../../.." && pwd)
kael=$(cd "${1:?Pass the Kael branch checkout}" && pwd)
walk=$(cd "${2:?Pass the Walk directory}" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LC_ALL=C PYTHONPATH="$root" LEAN_PATH="$tmp" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
mkdir "$tmp/src" "$tmp/out"
while read -r digest name; do
  case "$name" in
    *.lean) src="$kael/adversarial_self_abstractor/proofs" ;;
    *) src="$kael/benchmarks/oblique_discovery" ;;
  esac
  cp "$src/$name" "$tmp/src/"
done < "$here/kael.sha256"
cd "$tmp/src"
sha256sum -c "$here/kael.sha256" > "$tmp/checks"
for f in *.lean; do
  lean -DwarningAsError=true -o "$tmp/${f%.lean}.olean" "$f"
done > "$tmp/kael"
cmp "$here/kael.log" "$tmp/kael"
(cd "$here/../../carriers" && lean -DwarningAsError=true -o "$tmp/Information.olean" Information.lean > "$tmp/dep")
(cd "$here/../transfer" && lean -DwarningAsError=true -o "$tmp/Transfer.olean" Transfer.lean > "$tmp/trans")
cd "$here"
lean -DwarningAsError=true Warning.lean > "$tmp/warn"
lean -DwarningAsError=true Projection.lean > "$tmp/proj"
cmp lean.log "$tmp/warn"
cmp projection.log "$tmp/proj"
if grep -E 'sorryAx|native_decide|^axiom ' *.lean "$tmp/src/"*.lean "$tmp/kael" "$tmp/warn" "$tmp/proj"; then exit 1; fi
python3 kael.py "$tmp/src" "$tmp/out/kael.json"
python3 study.py "$walk" "$tmp/out"
python3 evaluate.py "$walk" "$tmp/out"
diff -qr results "$tmp/out"
printf '%s\n' 'All compiler logs, source hashes and numerical outputs verified.'
