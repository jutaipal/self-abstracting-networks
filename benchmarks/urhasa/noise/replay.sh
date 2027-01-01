#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=713
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
root=benchmarks/urhasa
bash "$root/theory/verify_noise.sh" > "$out/audit.txt"
cmp "$root/theory/noise_audit.txt" "$out/audit.txt"
python3 - <<'PY'
import inspect
import runpy
import unittest

suite = unittest.TestSuite()
for pattern in ("test_urhasa*.py", "test_polynomial*.py"):
    suite.addTests(unittest.defaultTestLoader.discover("tests", pattern=pattern))
for name, fn in runpy.run_path("tests/test_universal_math_graph_projector.py").items():
    if name.startswith("test_") and inspect.isfunction(fn):
        suite.addTest(unittest.FunctionTestCase(fn))
raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
PY
python3 -m benchmarks.urhasa.noise.run "$out"
for f in summary.json scores.tsv plans.json.gz; do
    cmp "$root/noise/results/$f" "$out/$f"
done
echo "Lean audit, unit tests and deterministic experiment outputs matched."
