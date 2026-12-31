"""
test_writer_reader_loops.py
End-to-end unit tests for the Math <-> Graph Writer-Reader Loop Debugger & Canonical v2:
  1. v1 Euler harmonic blowup vs v2 Yoshida symplectic 8-hop fixed point (Lean Thms 6-7)
  2. v1 polynomial breakdown on Pendulum & Michaelis-Menten vs v2 typed sin/mm_sat fixed points
  3. Wolfram confluence: syntactically bloated algebraic twin, Hodge gauge shift, and disconnected
     negative hypersphere balls collapse to identical canonical fixed points on Hop 1 (Lean Thms 4-5)
  4. RG noise-ball phase transition on Hodge curl (sub-noise -> 0, supra-noise -> preserved, Lean Thm 8)
  5. Honest irreversible losses: Lorenz chaotic trajectory divergence vs law preservation,
     and Wolfram rewrite micro-history hash loss vs exact macroscopic growth law (Lean Thm 9)
  6. Same-reader writer ablation confirms canonical Yoshida/RK4 & F47 pocket-aware writing helps ReaderV2
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from math_graph_ir import MathModel, MathTerm, build_12_model_zoo, evaluate_model_distance
from writer_reader_v1_v2 import GraphToMathReader, MathToGraphWriter, run_writer_reader_loop


def test_harmonic_oscillator_v1_euler_blowup_vs_v2_yoshida_fixed_point():
    m = build_12_model_zoo(seed=7070)["M01_HarmonicOscillator"]
    o1 = run_writer_reader_loop(m, MathToGraphWriter("v1"), GraphToMathReader("v1"), n_hops=8, seed=7070)
    o2 = run_writer_reader_loop(m, MathToGraphWriter("v2"), GraphToMathReader("v2"), n_hops=8, seed=7070)
    assert o1["hop8_err"] > 0.25 and o1["hop8_invariant_err"] > 1.0
    assert o2["hop8_err"] < 0.005 and o2["hop8_invariant_err"] < 0.01
    assert o2["regime"] == "EXACT_FIXED_POINT"


def test_nonlinear_trig_and_rational_models_fixed_in_v2():
    zoo = build_12_model_zoo(seed=7070)
    w1, r1 = MathToGraphWriter("v1"), GraphToMathReader("v1")
    w2, r2 = MathToGraphWriter("v2"), GraphToMathReader("v2")
    for mid in ("M02_DampedPendulum", "M03_MichaelisMenten"):
        o1 = run_writer_reader_loop(zoo[mid], w1, r1, n_hops=8, seed=7070)
        o2 = run_writer_reader_loop(zoo[mid], w2, r2, n_hops=8, seed=7070)
        assert o1["hop8_err"] > 1.0
        assert o2["hop8_err"] < 0.005 and o2["regime"] == "EXACT_FIXED_POINT"


def test_wolfram_gauge_confluence_and_graph_compression():
    zoo = build_12_model_zoo(seed=7070)
    w1 = MathToGraphWriter("v1")
    w2, r2 = MathToGraphWriter("v2"), GraphToMathReader("v2")

    # Algebraic twin (9 terms -> 4 canonical terms)
    m_bloat = zoo["M10_AlgebraicGaugeTwin"]
    m_min = MathModel(
        "M10_Min", "ode", ["u", "v"],
        terms=[
            MathTerm(0, "var", (1,), coef=1.5),
            MathTerm(0, "var", (0,), coef=-0.5),
            MathTerm(1, "var", (0,), coef=-0.8),
            MathTerm(1, "var", (1,), coef=-0.4),
        ],
        params=copy.deepcopy(m_bloat.params),
    )
    g1 = w1.write(m_bloat, seed=7070)
    g2a = w2.write(m_bloat, seed=7070)
    g2b = w2.write(m_min, seed=7070)
    assert g2a.size_complexity() < g1.size_complexity()
    assert evaluate_model_distance(r2.read(g2a, seed=7070), r2.read(g2b, seed=7070))["behav_err"] < 1e-4

    # Hodge gauge shift (+7.5 vs -12.0) -> identical canonical phi
    m_h1 = zoo["M07_HodgePotentialCurl"]
    m_h2 = copy.deepcopy(m_h1)
    m_h2.params["phi_raw"] = (np.asarray(m_h1.params["phi_raw"]) - 19.5).tolist()
    rh1 = r2.read(w2.write(m_h1, seed=7070), seed=7070)
    rh2 = r2.read(w2.write(m_h2, seed=7070), seed=7070)
    assert float(np.max(np.abs(np.asarray(rh1.params["phi_raw"]) - np.asarray(rh2.params["phi_raw"])))) < 1e-10


def test_hodge_rg_noise_ball_phase_transition():
    m_base = build_12_model_zoo(seed=7070)["M07_HodgePotentialCurl"]
    f_grad = np.asarray(m_base.params["f_grad"], dtype=np.float64)
    f_cu = np.asarray(m_base.params["f_curl"], dtype=np.float64)
    f_cu /= np.linalg.norm(f_cu)
    w2, r2 = MathToGraphWriter("v2"), GraphToMathReader("v2")

    # Sub-noise curl (gamma=0.05 at sigma=0.08) -> RG contracts to 0!
    m_sub = copy.deepcopy(m_base)
    m_sub.params["f_curl"] = (0.05 * f_cu).tolist()
    m_sub.params["f_total"] = (f_grad + 0.05 * f_cu).tolist()
    out_sub = run_writer_reader_loop(m_sub, w2, r2, n_hops=4, noise_sigma=0.08, seed=7070)
    assert "||curl||=0.000" in out_sub["final_eq"]

    # Supra-noise curl (gamma=1.40 at sigma=0.08) -> survives all 4 hops!
    m_sup = copy.deepcopy(m_base)
    m_sup.params["f_curl"] = (1.40 * f_cu).tolist()
    m_sup.params["f_total"] = (f_grad + 1.40 * f_cu).tolist()
    out_sup = run_writer_reader_loop(m_sup, w2, r2, n_hops=4, noise_sigma=0.08, seed=7070)
    assert "||curl||=0.000" not in out_sup["final_eq"]


def test_honest_irreversible_losses_wolfram_and_lorenz_chaos():
    zoo = build_12_model_zoo(seed=7070)
    w2, r2 = MathToGraphWriter("v2"), GraphToMathReader("v2")

    # Wolfram micro-history hash is irreversibly lost (inv_err == 1.0) while macro growth is exact (0.0)!
    out_wf = run_writer_reader_loop(zoo["M11_WolframHypergraphRule"], w2, r2, n_hops=6, seed=7070)
    assert out_wf["hop8_err"] < 1e-9
    assert out_wf["hop8_invariant_err"] == 1.0

    # Lorenz chaos at sigma=0.015: ODE law RHS error stays bounded (< 0.25) while 12s chaotic trajectory diverges (> 0.5)!
    out_lor = run_writer_reader_loop(zoo["M09_LorenzChaos"], w2, r2, n_hops=6, noise_sigma=0.015, seed=7070)
    assert out_lor["hop8_err"] < 0.25
    assert out_lor["hop8_traj_rmse"] > 0.50
    assert out_lor["hop8_err"] < 0.50 * out_lor["hop8_traj_rmse"]


def test_canonical_writer_helps_same_reader():
    zoo = build_12_model_zoo(seed=7070)
    r2 = GraphToMathReader("v2")
    # Same debugged ReaderV2 performs dramatically better reading Canonical WriterV2 than Naive WriterV1!
    for mid in ("M01_HarmonicOscillator", "M04_LotkaVolterra", "M05_ConservationDiffusion"):
        e_w1 = run_writer_reader_loop(zoo[mid], MathToGraphWriter("v1"), r2, n_hops=8, seed=7070)["hop8_err"]
        e_w2 = run_writer_reader_loop(zoo[mid], MathToGraphWriter("v2"), r2, n_hops=8, seed=7070)["hop8_err"]
        assert e_w2 < 0.05 * max(e_w1, 1e-3)
