#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp" PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEAN=${LEAN:-lean}
"$LEAN" --version
python3 -c 'import sys,numpy;print(sys.version.split()[0],numpy.__version__)'
(cd "$root" && sha256sum -c "$here/../finite_composition/INPUTS.sha256")
cd "$here"
sha256sum -c INPUTS.sha256
(cd ../carriers && "$LEAN" -DwarningAsError=true -o "$tmp/Information.olean" Information.lean > "$tmp/carrier.log")
for file in Trace Deadline Minimum Bypass
do
    "$LEAN" -DwarningAsError=true -o "$tmp/$file.olean" "$file.lean" >> "$tmp/proof.log"
done
cmp proof.log "$tmp/proof.log"
awk '/^theorem / {print $2}' Trace.lean Deadline.lean Minimum.lean Bypass.lean > "$tmp/expected"
cut -d"'" -f2 proof.log | cut -d. -f2 > "$tmp/actual"
cmp "$tmp/expected" "$tmp/actual"
test "$(wc -l < "$tmp/actual")" -eq 27
if grep -En 'sorryAx|native_decide|^axiom |\bsorry\b' "$tmp/carrier.log" proof.log Trace.lean Deadline.lean Minimum.lean Bypass.lean
then
    exit 1
fi
for s in controller deadline
do
    gcc -std=c11 -O2 -Wall -Wextra -Werror "$s.c" -o "$tmp/$s"
done
cd "$tmp"
for s in search vm score live diagnose
do
    python3 "$here/$s.py"
done
diff -r results "$here/results"
for t in live/*.csv live/summary.json
do
    cmp "$t" "$here/$t"
done
echo "27 new theorems checked, all results and one-bit policies reproduced."
if [ "${1:-}" = "--measure" ]; then
    dest=${2:?provide a new absolute directory}
    case "$dest" in /*) ;; *) echo "Use an absolute path." >&2;exit 2;; esac
    mkdir "$dest"
    sh "$here/measure.sh" "$dest/measured"
    for t in "$dest/measured/"*.csv
    do
        cut -d, -f1-11,16 "$t" > fresh
        cut -d, -f1-11,16 "$here/measured/$(basename "$t")" > orig
        cmp fresh orig
    done
    cd "$dest"
    python3 "$here/search.py"
    python3 "$here/score.py" "$dest/measured"
    python3 "$here/live.py" "$dest/live"
    echo "New measurements stored separately. Actual bits and times can vary."
fi
