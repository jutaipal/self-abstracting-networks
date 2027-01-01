#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=713
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
root=benchmarks/urhasa
bash "$root/theory/verify_calibration.sh" > "$out/audit.txt"
cmp "$root/theory/calibration_audit.txt" "$out/audit.txt"
python3 - <<'PY'
import inspect
import runpy
import unittest

suite = unittest.TestSuite()
for pattern in ("test_urhasa.py", "test_urhasa_discovery.py", "test_urhasa_noisy.py",
                "test_urhasa_calibrated.py", "test_polynomial*.py"):
    suite.addTests(unittest.defaultTestLoader.discover("tests", pattern=pattern))
for name, fn in runpy.run_path("tests/test_universal_math_graph_projector.py").items():
    if name.startswith("test_") and inspect.isfunction(fn):
        suite.addTest(unittest.FunctionTestCase(fn))
raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
PY
python3 "$root/calibration/exact.py" > "$out/risk.tsv"
cmp "$root/calibration/results/risk.tsv" "$out/risk.tsv"
python3 -m benchmarks.urhasa.calibration.run "$out"
for f in summary.json scores.tsv audit.json.gz; do
    cmp "$root/calibration/results/$f" "$out/$f"
done
echo "Lean audit, focused tests and decision records matched."
