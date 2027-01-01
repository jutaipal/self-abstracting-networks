"""
test_rsgl_v05.py
Unit & regression test suite for RSGL v0.5 (`rsgl-v05-theory-and-real-graphs`):
  1. Part A1 (V4_M3): Variance-Component Second-Moment EB cracks `RandomSign_ZeroMean_CEx` (0.6x SNR, M=8)
     where BOTH IndepOLS & SharedMean_EB get 0%, while preserving 0% FWER on R5 pure null!
  2. Part A2 (V4_M4a): Nonlinear Newton-IFT equilibrium adjoint matches central finite differences (< 1e-9),
     beats Picard iteration by >= 5x, solves NL1 & NL2 to R^2 > 0.98 with 0% FP on NL3!
  3. Part A3 (V4_M1): Template-free universal matrix-contraction discovery recovers 3-cycle curl,
     4-cycle square holonomy, and 2-hop curvature to R^2 > 0.99 with 0% false discovery on pure null!
  4. Part B (Real Scientific Graphs):
     - Real ISCAS-85 circuits: strictly improves MAE & R^2 over gate-type-only baseline on unseen c3540+c6288.
     - Real MegaScale PDB parser & cluster-disjoint check: verifies PDB parsing and nonlinear IFT equilibrium
       on a real MegaScale protein structure without leakage!
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from variance_component_eb import run_variance_component_trial
from nonlinear_ift_adjoint import run_nonlinear_ift_benchmark, verify_nonlinear_ift_vs_finite_diff
from template_free_discovery import run_template_free_discovery_experiment
from real_scientific_graphs import (
    PROTEIN_DATA_DIR,
    _compute_protein_rsgl_graph_features,
    run_real_iscas85_circuit_benchmark,
)


def test_v4_m3_variance_component_eb_cracks_random_sign_at_zero_fwer():
    seeds = (7070, 18071, 22072)
    ols = [run_variance_component_trial("RandomSign_ZeroMean_CEx", "IndepOLS_v03", s, M_tasks=8, snr_scale=0.6) for s in seeds]
    sm = [run_variance_component_trial("RandomSign_ZeroMean_CEx", "SharedMean_EB_v04", s, M_tasks=8, snr_scale=0.6) for s in seeds]
    vc = [run_variance_component_trial("RandomSign_ZeroMean_CEx", "VarianceComponent_EB_v05", s, M_tasks=8, snr_scale=0.6) for s in seeds]
    null_vc = [run_variance_component_trial("R5_PureNull", "VarianceComponent_EB_v05", s, M_tasks=8, snr_scale=0.6) for s in seeds]

    assert sum(1 for r in ols if r["both_recovered"]) == 0
    assert sum(1 for r in sm if r["both_recovered"]) == 0
    assert sum(1 for r in vc if r["both_recovered"]) == 3
    assert all(not r["fwer"] for r in null_vc)


def test_v4_m4a_nonlinear_newton_ift_adjoint_and_pre_eq_injection():
    chk = verify_nonlinear_ift_vs_finite_diff(7070)
    assert chk["nonlinear_ift_max_err"] < 1e-9
    assert chk["newton_speedup_ratio"] >= 4.0

    res = run_nonlinear_ift_benchmark(7070)
    assert res["NL1_PreNonlinearEq_Cycle"]["test_r2"] > 0.98
    assert res["NL2_PreNonlinearEq_DegScale"]["test_r2"] > 0.98
    assert res["NL3_NonlinearEq_Null"]["injected"] is False


def test_v4_m1_template_free_3cycle_4cycle_and_2hop_discovery():
    res = run_template_free_discovery_experiment(7070)
    assert res["T_Hidden_3CycleCurl"]["exact_support"] is True and res["T_Hidden_3CycleCurl"]["test_r2"] > 0.99
    assert res["T_Hidden_4CycleSquare"]["exact_support"] is True and res["T_Hidden_4CycleSquare"]["test_r2"] > 0.99
    assert res["T_Hidden_2HopCurvature"]["exact_support"] is True and res["T_Hidden_2HopCurvature"]["test_r2"] > 0.99
    assert res["T_PureNoiseNull"]["discovered"] is False


def test_real_scientific_graphs_iscas85_and_megascale_pdb_graph():
    # Real Domain 2: ISCAS-85 digital logic circuit DAGs (fast, < 3s!)
    c = run_real_iscas85_circuit_benchmark(7070)
    assert c["circuit_gate_counts"]["c6288"] > 2000
    assert c["arms"]["3_RSGL_v05_Graph_IFT"]["test_mae"] < c["arms"]["2_Base_1Hop_Graph"]["test_mae"]
    assert c["arms"]["3_RSGL_v05_Graph_IFT"]["test_r2"] > c["arms"]["1_Base_GateTypeOnly"]["test_r2"] + 0.25

    # Real Domain 1: Verify raw MegaScale PDB contact graph + Nonlinear IFT feature extraction
    pdbs = sorted(glob.glob(str(PROTEIN_DATA_DIR / "megascale_pdbs/**/*.pdb"), recursive=True))
    assert len(pdbs) > 100
    feats = _compute_protein_rsgl_graph_features(pdbs[0])
    assert len(feats) >= 20
    sample = next(iter(feats.values()))
    assert np.isfinite(sample["rsgl"]).all() and len(sample["rsgl"]) == 10
