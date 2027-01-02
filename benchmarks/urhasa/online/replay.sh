#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=713
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
root=benchmarks/urhasa
bash "$root/theory/verify_online.sh" > "$out/audit.txt"
cmp "$root/theory/online_audit.txt" "$out/audit.txt"
python3 - <<'PY'
import inspect
import runpy
import unittest

suite = unittest.TestSuite()
for pattern in ("test_urhasa.py", "test_urhasa_discovery.py", "test_urhasa_noisy.py",
                "test_urhasa_calibrated.py", "test_urhasa_online.py", "test_polynomial*.py"):
    suite.addTests(unittest.defaultTestLoader.discover("tests", pattern=pattern))
for name, fn in runpy.run_path("tests/test_universal_math_graph_projector.py").items():
    if name.startswith("test_") and inspect.isfunction(fn):
        suite.addTest(unittest.FunctionTestCase(fn))
raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
PY
python3 -m benchmarks.urhasa.online.run "$out"
python3 -m benchmarks.urhasa.online.quotas > "$out/quotas.tsv"
python3 "$root/online/continuous.py" > "$out/continuous.tsv"
for f in continuous.tsv quotas.tsv budget.tsv worlds.tsv summary.tsv policies.json.gz; do
    cmp "$root/online/results/$f" "$out/$f"
done
echo "Lean audit, focused tests and online policy records matched."
