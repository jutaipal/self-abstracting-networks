#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "${1:?Pass path to a SAN clone containing 514e6139}" && pwd)
cd "$(dirname "$0")"
rev=514e6139a1763dad332d8ff9d1abdec919e4242a
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/src"
touch "$scratch/src/__init__.py"
extract_checked_source() {
    git -C "$repo" show "$rev:adversarial_self_extraction/core/$1.py" > "$scratch/src/$1.py"
    test "$(git hash-object "$scratch/src/$1.py")" = "$2"
}
extract_checked_source interfaces bf8d99880dcd113f346c7e1a1e183f7e881ad3c9
extract_checked_source rule_ebm cdd4178dce95a70a63a5d396d66f1d26ca5b0924
extract_checked_source fluid_hybrid 4410a29ca9a24139f8b47afa5746038c67a84158
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cp check.py "$scratch/"
nohup python3 "$scratch/check.py" > "$scratch/run.json"
cat "$scratch/run.json"
diff -u results.json "$scratch/run.json"
