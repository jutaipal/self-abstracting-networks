#!/usr/bin/env bash
set -euo pipefail
# Reproducible end-to-end replay for SAN Learnable Graph-Writing Rules.
src=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$src/../.." && pwd)
cd "$repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 benchmarks/graph_rule_learner/test_graph_rule_learner.py
python3 benchmarks/graph_rule_learner/go_pilot.py
python3 benchmarks/graph_rule_learner/run_benchmark.py
python3 benchmarks/graph_rule_learner/build_figures_and_pdf.py
