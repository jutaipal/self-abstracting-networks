#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 -u exp1_full_goa_and_quadripartite_v11.py
python3 -u exp2_qm9_134k_scaling_uncertainty_v11.py
python3 -u exp3_tdc_admet_motifs_pcba_v11.py
python3 -u exp4_dialect_transfer_v11.py
python3 -u run_biomed_v11_benchmark.py
python3 -u make_figures.py
python3 -u build_report_pdf.py
pytest -q test_biomed_v11.py
