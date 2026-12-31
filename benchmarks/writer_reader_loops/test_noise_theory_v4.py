"""
test_noise_theory_v4.py
Unit & regression tests for the Unified Noise-Geometry & Finite-Representation Theory (v4):
  - Blind Noise-Geometry Classifier accurately identifies N0..N5 on M01 Harmonic
  - Hampel + Huber Weak-Form (v4) beats Gaussian L2 Weak-Form (v3) under heavy-tailed outliers (N1)
    on M06 SIR, M09 Lorenz, and M12 Hybrid Rare Pocket
  - Direct verification of Weak-Form Window Scaling Gap (White ~ -3 vs Ito SDE ~ -1, Lean Thm 23)
  - Direct verification of Exact Constant Sensor Offset Annihilation (mu_0 = +100.0, Lean Thm 18)
  - Finite-Representation (NO infinite 0.333... decimals):
      * Farey-Q recovers M09 Lorenz (-8/3) to 0.00000 across 8 hops (snap=True)
      * Dyadic-B6 snaps M09 Lorenz to zero compounding drift (d12=0.00000) despite 3 not dividing 2^B
      * M17 Irrational Harmonic (-pi, -sqrt(2)/2) discovers Archimedes -22/7 in farey_q8, snaps to
        d12=0.00000, triggers false alarm under zero-allowance audit, and passes under allowance-aware audit!
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from math_graph_ir import build_12_model_zoo
from writer_reader_v3 import GraphToMathReaderV3, build_weak_test_weights, run_v3_loop
from noise_models_v4 import (
    NOISE_TYPES,
    FiniteGraphReaderV4,
    MultiNoiseMathToGraphWriter,
    NoiseMatchedReaderV4,
    build_m17_irrational_harmonic,
    classify_trajectory_noise_blind,
    evaluate_finite_repr_allowance_audit,
)


def test_blind_noise_classifier_all_six_types_on_m01():
    """Blind multi-lag D3 variogram classifier accurately identifies all 6 noise families on M01."""
    m01 = build_12_model_zoo(7070)["M01_HarmonicOscillator"]
    for nt in NOISE_TYPES:
        w = MultiNoiseMathToGraphWriter(noise_type=nt)
        g = w.write(m01, noise_sigma=0.025, seed=7070)
        pred = classify_trajectory_noise_blind(g.payload["trajs"], g.payload["dt"])["noise_class"]
        assert pred == nt, f"Expected {nt}, got {pred}"


def test_huber_v4_crushes_v3_under_outliers_on_sir_lorenz_and_m12():
    """Under 6% heavy-tailed outliers, v4 Hampel+Huber dramatically beats v3 L2 on SIR, Lorenz & M12."""
    zoo = build_12_model_zoo(7070)
    r3, r4 = GraphToMathReaderV3(), NoiseMatchedReaderV4()
    w = MultiNoiseMathToGraphWriter(noise_type="N1_Outliers", outlier_prob=0.06)

    sir3 = run_v3_loop(zoo["M06_BipartiteSIR"], w, r3, n_hops=8, noise_sigma=0.010, seed=7070)
    sir4 = run_v3_loop(zoo["M06_BipartiteSIR"], w, r4, n_hops=8, noise_sigma=0.010, seed=7070)
    assert sir4["hop8_err"] < 0.12
    assert sir4["hop8_err"] < 0.25 * sir3["hop8_err"]

    lor3 = run_v3_loop(zoo["M09_LorenzChaos"], w, r3, n_hops=8, noise_sigma=0.025, seed=7070)
    lor4 = run_v3_loop(zoo["M09_LorenzChaos"], w, r4, n_hops=8, noise_sigma=0.025, seed=7070)
    assert lor4["hop8_err"] < 0.03
    assert lor4["hop8_err"] < 0.40 * lor3["hop8_err"]

    m12_3 = run_v3_loop(zoo["M12_HybridRarePocket_F06"], w, r3, n_hops=8, noise_sigma=0.15, seed=7070)
    m12_4 = run_v3_loop(zoo["M12_HybridRarePocket_F06"], w, r4, n_hops=8, noise_sigma=0.15, seed=7070)
    assert m12_4["hop8_err"] < 0.12
    assert m12_4["hop8_err"] < 0.30 * m12_3["hop8_err"]


def test_constant_offset_annihilation_and_ito_vs_white_scaling():
    """Verify Lean Thm 18 (constant offset leakage = 0) and Lean Thm 23 (White w^-3 vs Ito w^-1)."""
    _, dpsi = build_weak_test_weights(10, 0.05, power=3)
    assert abs(float(np.sum(dpsi * 100.0))) < 1e-12

    m_long = build_12_model_zoo(7070)["M01_HarmonicOscillator"]
    m_long.params["dt"] = 0.04
    m_long.params["steps"] = 320
    hws = [3, 6, 12, 18]
    slopes = {}
    for nt in ("N0_Gaussian", "N5_ProcessSDE"):
        w_n = MultiNoiseMathToGraphWriter(noise_type=nt)
        g_n = w_n.write(m_long, noise_sigma=0.025, seed=7070)
        vs = []
        for hw in hws:
            psi_w, dpsi_w = build_weak_test_weights(hw, 0.04, power=3)
            errs = []
            for tn in g_n.payload["trajs"]:
                fn = m_long.rhs_ode(tn)
                for c in range(hw, tn.shape[0] - hw, 2):
                    sl = slice(c - hw, c + hw + 1)
                    errs.append(float(np.mean((-(dpsi_w @ tn[sl]) - (psi_w @ fn[sl])) ** 2)))
            vs.append(float(np.mean(errs)))
        slopes[nt] = float(np.polyfit(np.log(hws), np.log(vs), 1)[0])
    # White measurement noise contracts much faster (~ -3) than Ito SDE (~ -1)!
    assert slopes["N0_Gaussian"] < -2.3
    assert slopes["N5_ProcessSDE"] > -1.6
    assert slopes["N0_Gaussian"] < slopes["N5_ProcessSDE"] - 1.0


def test_finite_repr_zero_infinites_and_systematic_allowance():
    """Verify Lean Thms 26-28: Farey-Q exact on Lorenz -8/3, Dyadic-B6 lattice-snaps, and
    M17 Irrational (-pi, -sqrt(2)/2) needs systematic representation error allowance epsilon_rep."""
    m09 = build_12_model_zoo(7070)["M09_LorenzChaos"]
    m17 = build_m17_irrational_harmonic()

    # Farey-Q8 represents -8/3 EXACTLY as (-8, 3) with zero infinites -> 0.00000 across 8 hops!
    r_f = evaluate_finite_repr_allowance_audit(m09, "farey_q8", allowance_eps_rep=0.005, n_hops=8, seed=7070)
    assert r_f["exact_lattice_snap"] is True
    assert r_f["hop8_vs_m0"] < 1e-9
    assert "-8/3" in r_f["finite_tokens"]

    # Dyadic-B6 cannot represent -8/3 exactly (3 does not divide 2^6), yet snaps identically (d12=0)!
    r_d = evaluate_finite_repr_allowance_audit(m09, "dyadic_b6", allowance_eps_rep=0.010, n_hops=8, seed=7070)
    assert r_d["true_eps_rep"] > 0.0
    assert r_d["exact_lattice_snap"] is True
    assert r_d["compounding_drift_h8_minus_h1"] < 1e-9

    # M17 Irrational (-pi, -sqrt(2)/2) -> Farey-Q8 finds -22/7, snaps cleanly, needs allowance!
    r_17 = evaluate_finite_repr_allowance_audit(m17, "farey_q8", allowance_eps_rep=0.012, n_hops=8, seed=7070)
    assert "-22/7" in r_17["finite_tokens"]
    assert r_17["exact_lattice_snap"] is True
    assert r_17["zero_allowance_false_alarm"] is True
    assert r_17["allowance_aware_false_alarm"] is False
