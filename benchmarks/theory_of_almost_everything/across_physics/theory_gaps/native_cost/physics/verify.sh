#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d ../.physics-check.XXXXXX)
tmp=$(cd "$tmp" && pwd)
trap 'rm -rf "$tmp"' EXIT
export LEAN_PATH="$tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/../../../../../..:$PWD/../../../total_mdl:$PWD/../../..:$PWD/../../../expansion:$PWD/../../../..${PYTHONPATH:+:$PYTHONPATH}"
LEAN=${LEAN:-lean}
"$LEAN" --version
"$LEAN" -DwarningAsError=true --root=../../attribution -o "$tmp/Attribution.olean" ../../attribution/Attribution.lean
"$LEAN" -DwarningAsError=true Physics.lean
"$LEAN" -DwarningAsError=true Quadratic.lean
cp ./*.py "$tmp/"
(
    cd "$tmp"
    python3 -B -c 'import sys,numpy,scipy,pandas;print(sys.version.split()[0],numpy.__version__,scipy.__version__,pandas.__version__)'
    python3 -B representations.py
    python3 -B design.py
    python3 -B challenge.py
    python3 -B curvature.py
    python3 -B measured.py
)
diff -r out "$tmp/out"
echo "Independent replay matched all archived outputs."
