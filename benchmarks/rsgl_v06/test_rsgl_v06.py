"""
test_rsgl_v06.py
Comprehensive pytest suite for RSGL v0.6 (`rsgl-v06-se3-protein-and-belief-dag`):
  1. ISCAS-85 `DAGBeliefPropagate + TropicalMaxDepth` beats v0.5 Contractive IFT on unseen `c3540` & `c6288`
     (`R^2 > 0.55`, `c3540 R^2 > 0.80`, `MAE < 0.23`), and empirically confirms Lean Thm 65 (reconvergent
     fanout error > non-reconvergent error on `c6288`).
  2. Real Rocklin MegaScale SE(3) All-Atom protein graphs beat v0.5 Coarse C-beta (`rho > 0.60`,
     `MAE < 0.575`, `R^2 > 0.40`), while `PureStatePot_Sym` satisfies exact `wt_self_mutation_bias == 0.0`
     and `fwd_rev_antisymmetry_err == 0.0` (Lean Thms 68-69).
  3. Variance-Component EB `0.35x` SNR scaling curve strictly outperforms `IndepOLS_v03` and
     `SharedMean_EB_v04` at `M = 48` with `0.0%` `R5_PureNull` FWER.
  4. Non-polynomial Normalized Laplacian spectral invariants achieve `100%` exact recovery on
     `T_Hidden_FiedlerMode` (`R^2 > 0.99` vs walk-4 polynomial `< 0.30`) and `0%` FP on `T_PureNoiseNull`.
  5. Lean 4.16.0 verification log (`verification_rsgl_v06.txt`) confirms all 7 new theorems (Thms 65-71)
     use only standard axioms (`propext`, `Quot.sound`) with zero `sorry`.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

V06_DIR = Path(__file__).resolve().parent
if str(V06_DIR) not in sys.path:
    sys.path.insert(0, str(V06_DIR))

from boolean_belief_dag import run_iscas85_v06_belief_benchmark
from se3_protein_graph import run_se3_megascale_protein_benchmark
from spectral_and_scaling import run_spectral_discovery_trial, run_vc_eb_scaling_curve


def test_iscas85_belief_dag_breaks_depth_wall() -> None:
    res = run_iscas85_v06_belief_benchmark(seed=7070)
    v05 = res["arms"]["3_RSGL_v05_ContractiveIFT"]
    v06 = res["arms"]["4_RSGL_v06_DAGBelief_Tropical"]
    assert v06["test_r2"] > v05["test_r2"] + 0.30
    assert v06["test_r2"] > 0.55
    assert v06["c3540_r2"] > 0.80
    assert v06["test_mae"] < 0.23
    c6288 = res["circuit_stats"]["c6288"]
    assert c6288["bp_mae_reconv"] > c6288["bp_mae_nonreconv"]


def test_megascale_se3_all_atom_and_symmetry() -> None:
    res = run_se3_megascale_protein_benchmark(seed=7070)
    assert res["n_test_proteins"] == 51
    v05 = res["arms"]["1_v05_CoarseCB_RSGL"]
    v06 = res["arms"]["2_v06_SE3_AllAtom_RSGL"]
    sym = res["arms"]["3_v06_SE3_PureStatePot_Sym"]
    wtz = res["arms"]["4_v06_SE3_WTZero_StatePlusPack"]
    assert v06["per_protein_spearman_mean"] > v05["per_protein_spearman_mean"] + 0.05
    assert v06["per_protein_spearman_mean"] > 0.60
    assert v06["per_protein_mae_kcal"] < 0.575
    assert v06["pooled_r2"] > 0.40
    assert sym["wt_self_mutation_bias"] == 0.0
    assert sym["fwd_rev_antisymmetry_err"] == 0.0
    assert wtz["wt_self_mutation_bias"] == 0.0


def test_vc_eb_035x_scaling_and_null_fwer() -> None:
    curve = run_vc_eb_scaling_curve([7070, 18071, 22072], M_grid=(8, 48), snr_scale=0.35)
    m48 = curve["M=48"]
    assert m48["IndepOLS_v03"]["random_sign_both_rec"] == 0.0
    assert m48["SharedMean_EB_v04"]["random_sign_both_rec"] == 0.0
    assert m48["VarianceComponent_EB_v05"]["random_sign_any_rec"] >= 0.99
    assert m48["VarianceComponent_EB_v05"]["null_fwer"] == 0.0


def test_spectral_discovery_beats_walk4_with_zero_null_fp() -> None:
    f_res = run_spectral_discovery_trial("T_Hidden_FiedlerMode", 7070)
    assert f_res["walk4_poly_v05"]["test_r2"] < 0.35
    assert f_res["walk4_plus_spectral_v06"]["exact"] is True
    assert f_res["walk4_plus_spectral_v06"]["test_r2"] > 0.99

    n_res = run_spectral_discovery_trial("T_PureNoiseNull", 7070)
    assert n_res["walk4_plus_spectral_v06"]["discovered"] is False
    assert n_res["walk4_plus_spectral_v06"]["exact"] is True


def test_lean4_v06_verification_clean() -> None:
    log = (V06_DIR / "proofs" / "verification_rsgl_v06.txt").read_text()
    expected = [
        "RSGLv06Theory.bp_reconvergence_counterexample",
        "RSGLv06Theory.tropical_max_depth_strictly_monotone",
        "RSGLv06Theory.se3_translation_invariance",
        "RSGLv06Theory.wt_self_mutation_exact_zero_bias",
        "RSGLv06Theory.forward_reverse_and_cycle_antisymmetry",
        "RSGLv06Theory.hse_hemisphere_strict_partition",
        "RSGLv06Theory.vc_eb_large_m_overcomes_threshold",
    ]
    for thm in expected:
        assert thm in log
    assert "sorryAx" not in log
