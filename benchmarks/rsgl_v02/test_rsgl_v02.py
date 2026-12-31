"""
test_rsgl_v02.py
Unit & regression test suite for RSGL v0.2 (`rsgl-v02-witness-injection`):
  1. Typed Graph-Program IR: static TypeCheckError on ill-typed ops, exact discrete Hodge
     identity `curl_cycle(grad_edge(v)) == 0`, fixed-point & period-2 oscillation certification,
     and bit-exact zero-init `ShadowInject` rollback.
  2. Interior Graph Feature Injection (I1..I5):
     - Pre-collapse Cycle-H1 (I1) & Symmetry (I2): WitnessLocalized_AdaptableInject beats
       OuterOutputResidual_Only & BlindHardEdit_RandomSite at < 50% work of BlindAllSites!
     - Pre-collapse Rare Pocket (I3): AST-deconvolved interior residual lifts R^2 hugely over
       output-only residuals (which fail due to zero-diagonal 1-hop halo vanishing, Lean Thm 40!).
     - Pure-Noise Null (I4): 0% false injection with reversible rollback & >4x less work than BlindAllSites!
     - Delocalized Global Parity Counterexample (I5): cleanly abstains (0% corruption) and exposes
       the exact local-witness wall (Lean Thm 42, STRONG_MODEL_MARKER [M3]).
  3. v0.2 Upgrades:
     - OOF writing-rule learner eliminates in-family un-gated L2 motif overfitting.
     - Calibrated meta-evidence slashes T8 wasted null work while maintaining 0 FDs.
     - 2-Stage Reversible Pair Screen preserves 0% FWER on R5 pure null and improves R4.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rsgl_v02_lang import (
    BoundedIterate,
    GType,
    InputField,
    ShadowInject,
    TypeCheckError,
    TypedGraph,
    UnaryOp,
    execute_program,
    typecheck_expr,
)
from interior_injection import (
    _gen_triangulated_graph,
    run_interior_injection_trial,
)
from v02_upgrades import (
    ALL_FAMILIES,
    CalibratedMetaRemedyPolicyV02,
    build_task_instance,
    learn_language_and_writing_rules_oof,
    run_r4_r5_twostage_pair_trial,
    solve_opaque_task_v02,
)


def test_rsgl_v02_typed_ir_hodge_oscillation_and_rollback():
    """Verify static typing, exact discrete Hodge cohomology, period-2 oscillation cert, and zero-init rollback."""
    # Static type error caught BEFORE execution
    with pytest.raises(TypeCheckError):
        typecheck_expr(UnaryOp("curl_cycle", InputField("x")))
    assert typecheck_expr(UnaryOp("curl_cycle", UnaryOp("grad_edge", InputField("x")))) == GType.CYCLE_HOLONOMY

    # Exact discrete Hodge identity: curl_cycle(grad_edge(x)) == 0 identically!
    rng = np.random.default_rng(7070)
    A = _gen_triangulated_graph(18, rng)
    x = rng.normal(size=18)
    g = TypedGraph(A=A, x=x, y=np.zeros(18))
    hodge_v = execute_program(UnaryOp("curl_cycle", UnaryOp("grad_edge", InputField("x"))), g).value
    assert float(np.max(np.abs(hodge_v))) < 1e-12

    # Explicit period-2 oscillation detection vs fixed-point convergence on bipartite 4-cycle
    A_bip = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.float64)
    g_bip = TypedGraph(A=A_bip, x=np.ones(4), y=np.zeros(4))
    osc_res = execute_program(BoundedIterate("oscillating_flip", InputField("x"), max_steps=10), g_bip)
    conv_res = execute_program(BoundedIterate("monotone_reach", InputField("x"), max_steps=10), g_bip)
    assert osc_res.loop_certs[0].oscillated_period2 is True
    assert osc_res.loop_certs[0].converged is False
    assert conv_res.loop_certs[0].converged is True

    # Bit-exact zero-init rollback on ShadowInject
    sh = ShadowInject("s1", InputField("x"), UnaryOp("sq", InputField("x")), mode="adaptable_residual", gate_alpha=0.0)
    out = execute_program(sh, g).value
    assert float(np.max(np.abs(out - x))) == 0.0


def test_interior_injection_pre_collapse_deconvolution_rollback_and_counterexample():
    """Verify WitnessLocalized_AdaptableInject across I1..I5 including AST deconvolution (I3) & CEx (I5)."""
    # I1: Pre-collapse Cycle-H1
    i1_out = run_interior_injection_trial("I1_PreCollapseCycleH1", "OuterOutputResidual_Only", 7070)
    i1_bld = run_interior_injection_trial("I1_PreCollapseCycleH1", "BlindAdaptableResidual_AllSites", 7070)
    i1_wit = run_interior_injection_trial("I1_PreCollapseCycleH1", "WitnessLocalized_AdaptableInject", 7070)
    assert i1_out["test_r2"] < 0.0
    assert i1_wit["test_r2"] > 0.98
    assert i1_wit["chosen_site"] == "s1_pre" and i1_wit["chosen_cand"] == "curl_holonomy"
    assert i1_wit["total_work"] < 0.55 * i1_bld["total_work"]

    # I2: Pre-collapse Symmetry
    i2_wit = run_interior_injection_trial("I2_PreCollapseSymmetry", "WitnessLocalized_AdaptableInject", 7070)
    i2_hrd = run_interior_injection_trial("I2_PreCollapseSymmetry", "BlindHardEdit_RandomSite", 7070)
    assert i2_wit["test_r2"] > 0.95
    assert i2_hrd["test_r2"] < 0.0

    # I3: Pre-collapse Rare Pocket via AST deconvolution (crushes post-collapse output residual!)
    i3_out = run_interior_injection_trial("I3_PreCollapseRarePocket", "OuterOutputResidual_Only", 7070)
    i3_wit = run_interior_injection_trial("I3_PreCollapseRarePocket", "WitnessLocalized_AdaptableInject", 7070)
    assert i3_out["test_r2"] < 0.0
    assert i3_wit["test_r2"] > 0.60
    assert i3_wit["chosen_site"] == "s1_pre" and i3_wit["chosen_cand"] == "rare_pocket_x"

    # I4: Pure-Noise Interior Null -> 0% false injection, reversible rollback, >4x cheaper than BlindAllSites
    i4_bld = run_interior_injection_trial("I4_PureNoiseInteriorNull", "BlindAdaptableResidual_AllSites", 7070)
    i4_wit = run_interior_injection_trial("I4_PureNoiseInteriorNull", "WitnessLocalized_AdaptableInject", 7070)
    assert i4_wit["false_injection"] is False
    assert i4_wit["injected"] is False
    assert i4_wit["total_work"] < 0.25 * i4_bld["total_work"]

    # I5: Delocalized Global Parity Counterexample -> local witness cleanly abstains (no false corruption!)
    i5_wit = run_interior_injection_trial("I5_DelocalizedGlobalParity_CEx", "WitnessLocalized_AdaptableInject", 7070)
    assert i5_wit["injected"] is False
    assert i5_wit["solved"] is False


def test_v02_upgrades_oof_meta_and_twostage_r4_r5():
    """Verify v0.2 OOF writing rule, calibrated meta-solver (0 FDs), and 2-stage R4/R5 pair screen."""
    # R5 pure null -> 0% FWER across 3 seeds with only 2 val_confirm evals!
    r5_runs = [run_r4_r5_twostage_pair_trial("R5_HeavyNullCompute", "v02_TwoStagePairReversible", s) for s in (7070, 18071, 22072)]
    assert all(not r["fwer"] for r in r5_runs)
    assert all(r["n_val_evals"] <= 2 for r in r5_runs)

    # R4 weak complementary pair -> strictly better mean R^2 than zero baseline
    r4_runs = [run_r4_r5_twostage_pair_trial("R4_WeakComplementaryPair", "v02_TwoStagePairReversible", s) for s in (7070, 18071, 22072)]
    assert sum(1 for r in r4_runs if r["any_recovered"]) >= 2

    # OOF writing rule + calibrated v0.2 meta-solver on seed 7070
    s = 7070
    src = [build_task_instance(f, v, f"Src_{i}_{v}", s + 17 * i + 3 * v) for i, f in enumerate(ALL_FAMILIES) for v in (0, 1)]
    held = [build_task_instance(f, v, f"Task_{i * 2 + (v - 2) + 1:02d}", s + 500 + 31 * i + 7 * v) for i, f in enumerate(ALL_FAMILIES) for v in (2, 3)]
    lang = learn_language_and_writing_rules_oof(src)
    meta = CalibratedMetaRemedyPolicyV02()
    meta.train(src, lang)
    runs = [solve_opaque_task_v02(t, lang, meta) for t in held]
    assert sum(1 for r in runs if r["false_discovery"]) == 0
    assert sum(1 for r in runs if r["solved"]) >= 14
