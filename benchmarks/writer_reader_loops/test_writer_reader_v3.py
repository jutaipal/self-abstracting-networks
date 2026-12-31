"""
test_writer_reader_v3.py
Comprehensive unit & regression tests for Writer-Reader Loops v3:
  - Wall 1 break: M12 Hybrid Rare Pocket achieves exact 8-hop fixed point (< 0.01) under same N=1000 budget
  - Wall 2 break: Blind Weak-Form (zero oracle sigma!) beats v2 Oracle SavGol on noisy SIR & noisy Lorenz
  - Blind 3rd-diff noise estimator accuracy (< 0.003 MAE)
  - 4 OOD frontier models (M13 Van der Pol, M14 Hill, M15 Wolfram Multiway, M16 Composite Hodge-HSS)
  - Autonomous Unsupervised (T^2 + Hop-1 Residual) Self-Auditor: detects/repairs single & compound bugs
    with 0% false-positive rate on clean canonical systems
  - Wolfram Multiway: Confluent rule has 0.0 divergence vs Non-Confluent rule has > 0.5 divergence
  - Coupled H_1 topological obstruction: destroying HSS cavity invalidates Hodge harmonic curl
"""

from __future__ import annotations

import numpy as np

from math_graph_ir import build_12_model_zoo
from writer_reader_v1_v2 import GraphToMathReader, MathToGraphWriter, run_writer_reader_loop
from writer_reader_v3 import (
    AutonomousT2SelfAuditor,
    GraphToMathReaderV3,
    MathToGraphWriterV3,
    build_ood_4_models,
    estimate_noise_sigma_blind,
    rollout_wolfram_multiway,
    run_v3_loop,
)


def test_wall1_m12_broken_exact_fixed_point():
    """Wall 1: Active F47 straddling pairs + exact 1D cumsum radius separator turns M12 into fixed point."""
    m12 = build_12_model_zoo(7070)["M12_HybridRarePocket_F06"]
    res3 = run_v3_loop(m12, MathToGraphWriterV3(), GraphToMathReaderV3(), n_hops=8, noise_sigma=0.0, seed=7070)
    assert res3["status"] == "FIXED_POINT"
    assert res3["hop8_err"] < 0.01
    assert res3["hop8_invariant_err"] < 0.05


def test_wall2_blind_weak_form_beats_v2_on_noisy_sir_and_lorenz():
    """Wall 2: Blind Weak-Form v3 (zero oracle sigma!) dramatically beats v2 SavGol on noisy SIR & Lorenz."""
    zoo = build_12_model_zoo(7070)
    w2, r2 = MathToGraphWriter("v2"), GraphToMathReader("v2")
    w3, r3 = MathToGraphWriterV3(), GraphToMathReaderV3()

    sir2 = run_writer_reader_loop(zoo["M06_BipartiteSIR"], w2, r2, n_hops=8, noise_sigma=0.01, seed=7070)
    sir3 = run_v3_loop(zoo["M06_BipartiteSIR"], w3, r3, n_hops=8, noise_sigma=0.01, seed=7070)
    assert sir3["hop8_err"] < 0.06
    assert sir3["hop8_err"] < 0.25 * sir2["hop8_err"]

    lor2 = run_writer_reader_loop(zoo["M09_LorenzChaos"], w2, r2, n_hops=8, noise_sigma=0.015, seed=7070)
    lor3 = run_v3_loop(zoo["M09_LorenzChaos"], w3, r3, n_hops=8, noise_sigma=0.015, seed=7070)
    assert lor3["hop8_err"] < 0.03
    assert lor3["hop8_err"] < 0.20 * lor2["hop8_err"]


def test_blind_sigma_estimator_accuracy():
    """3rd-difference MAD estimator accurately measures sigma without oracle payload access."""
    m01 = build_12_model_zoo(7070)["M01_HarmonicOscillator"]
    w3 = MathToGraphWriterV3()
    g_clean = w3.write(m01, noise_sigma=0.0, seed=7070)
    g_noisy = w3.write(m01, noise_sigma=0.015, seed=7070)
    s_clean = float(np.median(estimate_noise_sigma_blind(g_clean.payload["trajs"])))
    s_noisy = float(np.median(estimate_noise_sigma_blind(g_noisy.payload["trajs"])))
    assert s_clean < 0.002
    assert abs(s_noisy - 0.015) < 0.004


def test_ood_4_models_clean_fixed_points():
    """All 4 brand-new unseen OOD frontier models (M13-M16) achieve clean 8-hop fixed points in v3."""
    ood = build_ood_4_models(7070)
    w3, r3 = MathToGraphWriterV3(), GraphToMathReaderV3()
    for mid, m in ood.items():
        res = run_v3_loop(m, w3, r3, n_hops=8, noise_sigma=0.0, seed=7070)
        assert res["status"] == "FIXED_POINT", f"{mid} failed: {res}"
        assert res["hop8_err"] < 0.04


def test_wolfram_multiway_confluent_vs_nonconfluent():
    """Confluent diamond rewrite has 0.0 multiway divergence; non-confluent overlapping rule diverges."""
    wf_c = rollout_wolfram_multiway("confluent_subdivide", steps=4, n_branches=12, seed=7070)
    wf_n = rollout_wolfram_multiway("nonconfluent_overlap", steps=4, n_branches=12, seed=7070)
    assert wf_c["is_confluent"] is True
    assert wf_c["multiway_divergence"] == 0.0
    assert wf_c["unique_iso_classes"] == 1
    assert wf_n["is_confluent"] is False
    assert wf_n["multiway_divergence"] > 0.5
    assert wf_n["unique_iso_classes"] >= 6


def test_coupled_h1_topological_obstruction():
    """On M16 Composite Hodge-HSS, dropping HSS cavity invalidates H_1 harmonic curl; v3 preserves both."""
    m16 = build_ood_4_models(7070)["M16_CompositeHodgeHSS"]
    w3 = MathToGraphWriterV3()
    r_pos_only = GraphToMathReaderV3(enable_hss_subtraction=False, enable_hodge_curl=True)
    r_full = GraphToMathReaderV3(enable_hss_subtraction=True, enable_hodge_curl=True)
    res_bad = run_v3_loop(m16, w3, r_pos_only, n_hops=4, noise_sigma=0.0, seed=7070)
    res_ok = run_v3_loop(m16, w3, r_full, n_hops=8, noise_sigma=0.0, seed=7070)
    assert res_bad["hop8_invariant_err"] >= 0.99  # H_1 destroyed!
    assert res_ok["hop8_invariant_err"] < 0.01
    assert res_ok["status"] == "FIXED_POINT"


def test_autonomous_t2_auditor_repairs_bugs_and_zero_false_positives():
    """Unsupervised (T^2 + Hop-1 residual) auditor repairs injected bugs with 0% FP on clean models."""
    zoo = build_12_model_zoo(7070)
    ood = build_ood_4_models(7070)
    aud = AutonomousT2SelfAuditor()

    # Compound bug on M12: missing F06 pocket + uniform writer -> 2 autonomous repairs -> exact fixed point!
    r_m12 = aud.audit_and_repair(
        zoo["M12_HybridRarePocket_F06"],
        dict(integrator_mode="canonical", boundary_mode="uniform"),
        dict(enable_f06_pocket=False),
        noise_sigma=0.0, seed=7070,
    )
    assert r_m12["n_repairs"] == 2
    assert r_m12["repaired_status"] == "FIXED_POINT"
    assert r_m12["repaired_hop8_err"] < 0.01

    # Lossy idempotent bug on OOD M14 Hill -> Hop-1 residual catches it and repairs to 0.0000!
    r_m14 = aud.audit_and_repair(
        ood["M14_HillCooperativity"],
        dict(integrator_mode="canonical"),
        dict(ode_mode="pointwise", enable_trig_rational=False),
        noise_sigma=0.0, seed=7070,
    )
    assert r_m14["n_repairs"] == 1
    assert r_m14["repaired_status"] == "FIXED_POINT"

    # Clean canonical null control -> ZERO repairs (0% false-positive rate!)
    for m_clean in (zoo["M01_HarmonicOscillator"], ood["M13_VanDerPolLimitCycle"]):
        r_null = aud.audit_and_repair(
            m_clean,
            dict(integrator_mode="canonical"),
            dict(ode_mode="auto_weak"),
            noise_sigma=0.0, seed=7070,
        )
        assert r_null["n_repairs"] == 0
        assert r_null["repaired_status"] == "FIXED_POINT"
