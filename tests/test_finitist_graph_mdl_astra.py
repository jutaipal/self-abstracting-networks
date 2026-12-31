"""Tests & Counterexamples for Astra's Finitist Graph-Math Agenda (S3_M3, S3_M1, S3_M2):
  - Bounded-degree universality (fan-in <= 2, fan-out <= 2)
  - Two-Part MDL (explicitly charging language cost L(L)) on structured vs. incompressible random tables!
  - S3_M1 finite ambiguity sets & discriminating probes (+ irresolvable flat-zone counterexample!)
  - S3_M2 finite-horizon certified shadowing (+ critical-point tangency failure counterexample!)
  - Cycle preservation (never silently treating finite-horizon truncation as convergence!)
"""
from __future__ import annotations

import numpy as np

from san.hasa import (
    CyclicMathObject,
    FiniteAmbiguityResolver,
    analyze_two_part_graph_mdl,
    certify_finite_horizon_expanding_shadowing,
    certify_finite_horizon_nonlinear_shadowing,
    compile_bounded_degree_universal,
    exact_finite_kolmogorov_boolean,
)


def test_s3_m3_bounded_degree_universality_and_two_part_mdl_vs_random_counterexample():
    # 1. Constructive bounded-degree universality (fan-in <= 2, fan-out <= 2) on arbitrary 2^6 = 64 table
    rng = np.random.default_rng(2027)
    rand_tbl = rng.integers(0, 8, size=64).tolist()
    g = compile_bounded_degree_universal(rand_tbl)
    assert g.max_fan_in() <= 2 and g.max_fan_out() <= 2
    for x, expected in enumerate(rand_tbl):
        assert g.eval(x) == expected

    # 2. Structured / reusable-subgraph table (periodic / parity-block structure on N=256, M=8):
    #    Bit-exact prefix-free Two-Part MDL (verified round-trip decoded!) achieves massive compression!
    structured = [((x & 7) ^ ((x >> 3) & 1)) for x in range(256)]
    rep_s = analyze_two_part_graph_mdl(structured, value_bits=3)
    assert rep_s.roundtrip_decoded_exact is True
    assert rep_s.congruence_dag_nodes < 30
    assert rep_s.compression_ratio_vs_raw > 2.0
    assert rep_s.beats_counting_bound is True

    # 3. COUNTEREXAMPLE (Incompressible pseudorandom table on N=256, M=8):
    #    Counting lower bound = 256 * 3 = 768 bits. Bit-exact prefix-free codec CANNOT cheat!
    rand_256 = rng.integers(0, 8, size=256).tolist()
    rep_r = analyze_two_part_graph_mdl(rand_256, value_bits=3)
    assert rep_r.roundtrip_decoded_exact is True
    assert rep_r.beats_counting_bound is False
    assert rep_r.two_part_total_mdl_bits >= rep_r.shannon_counting_lower_bound_bits


def test_exact_finite_space_kolmogorov_complexity_is_decidable():
    # 3-input Boolean functions (N = 8): exact minimum `{NOT, AND, XOR}` gate count!
    # 1. Constant 0 -> 0 gates
    r0 = exact_finite_kolmogorov_boolean([0] * 8, max_gates=2)
    assert r0.exact_gate_count == 0
    # 2. 3-bit parity `x0 XOR x1 XOR x2` -> exact K_S = 2 gates!
    parity3 = [((x & 1) ^ ((x >> 1) & 1) ^ ((x >> 2) & 1)) for x in range(8)]
    r_par = exact_finite_kolmogorov_boolean(parity3, max_gates=3)
    assert r_par.exact_gate_count == 2
    # 3. 3-bit majority `maj(x0, x1, x2)` -> cannot be done in 2 `{NOT, AND, XOR}` gates; takes >= 3!
    maj3 = [1 if bin(x).count("1") >= 2 else 0 for x in range(8)]
    r_maj = exact_finite_kolmogorov_boolean(maj3, max_gates=2)
    assert r_maj.exact_gate_count is None and r_maj.exhausted_budget is True


def test_s3_m1_finite_ambiguity_resolution_and_irresolvable_flat_zone_counterexample():
    # Nonlinear DAG: G(x0, x1) = clamp(|x0| + |x1|, 0, 3) on finite grid {-3..3}^2 (49 states)
    dom = [(a, b) for a in range(-3, 4) for b in range(-3, 4)]

    def nl_graph(x):
        return min(3, abs(x[0]) + abs(x[1]))

    res = FiniteAmbiguityResolver(nl_graph, dom)

    # Case 1: Symmetric abs fold at y=2 -> ambiguity set has 8 states; 2 sign/coord probes resolve uniquely!
    probes = {
        "sign_x0": lambda x: 1 if x[0] > 0 else (-1 if x[0] < 0 else 0),
        "sign_x1": lambda x: 1 if x[1] > 0 else (-1 if x[1] < 0 else 0),
        "x0_val": lambda x: x[0],
    }
    tr = res.resolve_with_discriminating_probes((1, -1), probes)
    assert tr.initial_ambiguity_size == 8
    assert tr.resolved_uniquely is True
    assert tr.final_ambiguity_size == 1
    assert tr.size_history[-1] < tr.size_history[0]

    # Case 2 (COUNTEREXAMPLE): Saturated clamp flat zone at y=3 with ONLY sign probes -> IRRESOLVABLE!
    #   (2, 2), (2, 3), (3, 2), (3, 3) all have y=3 AND identical signs (+1, +1)!
    #   Resolver MUST stop honestly with final_ambiguity_size > 1 (never hallucinating a unique inverse!).
    sign_only = {"sign_x0": probes["sign_x0"], "sign_x1": probes["sign_x1"]}
    tr_bad = res.resolve_with_discriminating_probes((2, 3), sign_only)
    assert tr_bad.resolved_uniquely is False
    assert tr_bad.final_ambiguity_size >= 4


def test_s3_m2_finite_horizon_certified_shadowing_and_tangency_counterexample():
    # 1. Exact integer expanding map x_{t+1} = 2*x_t over finite horizon H=14 with step defect |d_t| <= 3
    H = 14
    rng = np.random.default_rng(77)
    y = [10]
    for _ in range(H):
        defect = int(rng.integers(-3, 4))
        y.append(2 * y[-1] + defect)
    cert = certify_finite_horizon_expanding_shadowing(y, factor=2)
    assert cert.certified is True
    assert cert.is_infinite_horizon_proven is False  # NEVER conflated with H = infinity!
    assert cert.max_shadow_distance <= cert.max_step_defect_er
    # Naive forward rollout from y[0] diverges by thousands while certified shadow stays <= 3!
    assert cert.shadow_to_forward_rescue_ratio > 100.0

    # 2. Nonlinear hyperbolic map f(x) = 2.2 * x + 0.02 * sin(x) over finite horizon H=10
    f_hyp = lambda x: 2.2 * x + 0.02 * np.sin(x)
    df_hyp = lambda x: 2.2 + 0.02 * np.cos(x)
    y_nl = [0.15]
    for _ in range(10):
        y_nl.append(float(f_hyp(y_nl[-1]) + rng.uniform(-1e-3, 1e-3)))
    cert_nl = certify_finite_horizon_nonlinear_shadowing(f_hyp, df_hyp, y_nl)
    assert cert_nl.certified is True
    assert cert_nl.is_infinite_horizon_proven is False
    assert cert_nl.max_shadow_distance <= 2.0 * cert_nl.max_step_defect_er

    # 3. COUNTEREXAMPLE (Critical-point tangency): f(x) = x^2 near x = 0 has df(0) = 0 -> NOT hyperbolic!
    #    Certifier MUST return certified=False cleanly (no false shadowing claim!).
    cert_tan = certify_finite_horizon_nonlinear_shadowing(
        lambda x: x * x, lambda x: 2.0 * x, [0.0, 1e-3, 1e-3, 1e-3]
    )
    assert cert_tan.certified is False


def test_cyclic_objects_preserved_and_never_treated_as_convergence():
    # Exact zero-pi period-6 symplectic rotation S(q, p) = (q + p, -q)
    cyc = CyclicMathObject(
        name="symplectic_hex_period6",
        initial_state=(3, -5),
        step_fn=lambda qp: (qp[0] + qp[1], -qp[0]),
        expected_period=6,
        invariant_fn=lambda qp: qp[0] * qp[0] + qp[0] * qp[1] + qp[1] * qp[1],
    )
    ver = cyc.verify_cycle(max_steps=32)
    assert ver["found_cycle"] is True
    assert ver["period"] == 6
    assert ver["is_fixed_point"] is False
    assert ver["invariant_conserved"] is True
    assert ver["audit"]["termination_status"] == "cyclic_preserved"
    assert ver["audit"]["is_converged_fixed_point"] is False

    # Unfolding to finite horizon H=10 MUST report `finite_horizon_truncated`, NEVER converged!
    traj, audit = cyc.unfold(horizon_H=10)
    assert len(traj) == 11
    assert audit.termination_status == "finite_horizon_truncated"
    assert audit.is_converged_fixed_point is False
    assert audit.is_cyclic_object is True
