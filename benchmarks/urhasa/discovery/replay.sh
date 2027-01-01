#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1
root=benchmarks/urhasa/discovery
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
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
python3 -m benchmarks.urhasa.discovery.run "$out/results"
python3 -m benchmarks.urhasa.discovery.run --odd "$out/odd"
for panel in results odd; do
    python3 -m benchmarks.urhasa.discovery.summary "$out/$panel"
    python3 -m benchmarks.urhasa.discovery.work "$out/$panel"
    for f in "$root/$panel/"*.json.gz "$root/$panel/"*.tsv; do
        cmp "$f" "$out/$panel/$(basename "$f")"
    done
done
python3 -m benchmarks.urhasa.discovery.combined "$out" > "$out/combined.json"
cmp "$root/combined.json" "$out/combined.json"
echo "All deterministic artifacts matched."
