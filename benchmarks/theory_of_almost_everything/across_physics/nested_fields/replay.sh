#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
revision=1dcc2bf5f955cc1224a3e1307256e1fe86b68dae
mkdir -p inputs
for item in 'pulse Stat2Data/RepeatedPulse' 'visits geepack/respiratory'; do
    read -r name path <<<"$item"
    if [[ ! -f "inputs/$name.csv" ]]; then
        curl --fail --silent --show-error --location --retry 2 \
            "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/$revision/csv/$path.csv" \
            -o "inputs/$name.csv.tmp"
        mv "inputs/$name.csv.tmp" "inputs/$name.csv"
    fi
done
# The reader checks SHA-256 before using either file.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
for step in physics oscillations longitudinal self_code layouts; do
    python3 "$here/$step.py"
done
lean --version
lean -DwarningAsError=true "$here/Nested.lean" >out/verification.txt
grep '^theorem ' "$here/Nested.lean" | cut -d' ' -f2 | sort > expected
sed -E "s/^'Nested[.]([A-Za-z0-9_]+)'.*/\\1/" out/verification.txt | sort > actual
diff -u expected actual
if grep -Ev "^'Nested[.[:alnum:]_]*' (does not depend on any axioms|depends on axioms: \\[(propext|Quot.sound|propext, Quot.sound)\\])$" out/verification.txt; then
    echo 'Unexpected axiom dependency' >&2
    exit 1
fi
for f in "$here"/out/*; do cmp "$f" "out/${f##*/}"; done
echo 'All stored results reproduced.'
