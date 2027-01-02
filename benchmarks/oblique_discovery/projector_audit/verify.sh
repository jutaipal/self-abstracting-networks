#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE
here="$PWD/benchmarks/oblique_discovery/projector_audit"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
lean --version
python3 benchmarks/oblique_discovery/run_recursive_math_to_lean4.py --output "$tmp"
python3 tests/test_recursive_lean_projector.py --output "$tmp"
for result in results.json mutations.json; do
    cmp "$tmp/$result" "$here/$result"
done
# Keep the generated proof instances together, sharing the exact same evaluator.
{
    echo 'import GraphCertificate'
    for model in Cheb2 Cheb3 Cubes WL Nested Wave Constant Hybrid; do
        echo
        echo "namespace $model"
        sed -n '/^open RecursiveCertificate/,$p' "$tmp/$model.lean"
        echo "end $model"
    done
} >"$tmp/VerifiedModels.lean"
cmp "$tmp/VerifiedModels.lean" "$here/VerifiedModels.lean"
(cd san/recursive_universal && lean -DwarningAsError=true -o "$tmp/GraphCertificate.olean" GraphCertificate.lean)
LEAN_PATH="$tmp" lean -DwarningAsError=true "$here/VerifiedModels.lean"
echo "All eight certificates, numerical probes and rejection tests reproduced."
