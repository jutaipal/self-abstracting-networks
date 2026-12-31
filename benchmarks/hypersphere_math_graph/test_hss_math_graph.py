"""
test_hss_math_graph.py
End-to-end unit tests for Signed Hypersphere-Subtraction Graph Algebra (HSS-GraphLang):
  1. Exact Math -> Signed Nerve Graph -> Symbolic Math round-trip + Red Plenty Theorem 6 pruning
  2. CPU vs NVIDIA RTX 3060 GPU evaluation parity (FP64 < 1e-12)
  3. Static physical dimensional typechecker rejects ill-typed operators & accepts conserved diffusion/SIR
  4. Exact finite-graph mass conservation (Lean Theorem 12) for diffusion and bipartite SIR
  5. Cycle-witness noise-ball gate separates pure scalar potential from non-conservative curl
  6. Multi-lobe falsification confirms Lean Theorem 11 (greedy lands in hole; active probe escapes)
  7. Null pure-noise control rejects spurious structure (0 false positives)
  8. Reversible coarse-graining compresses fine symmetric graph and splits only broken cluster on OOD
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from hss_core import (
    BallSpec,
    DIM_LEN,
    DIM_MASS,
    DIM_TIME,
    DimensionalTypeError,
    EdgeIncidenceGraph,
    PhysicalIncidenceGraph,
    SignedBallModel,
    build_symmetric_incidence_graph,
    check_dim_equal,
    compile_balls_to_nerve_graph,
    compile_sir_to_bipartite_graph,
    decompile_nerve_graph_to_math,
    eval_nerve_graph_cpu,
    eval_nerve_graph_gpu,
)
from hasa_hss_discovery import (
    binary_iou_f1,
    discover_hodge_field,
    discover_reversible_coarse_graining,
    discover_signed_ball_model,
    run_multilobe_active_disambiguation,
)


def test_nerve_compile_red_plenty_pruning_and_symbolic_decompile_roundtrip():
    """Verifies Lean Theorem 6 empirically: disconnected negative ball is pruned with 0 semantic drift."""
    model = SignedBallModel(
        pos_balls=[BallSpec((0.0, 0.0), 2.0, +1)],
        neg_balls=[
            BallSpec((0.0, 0.0), 1.0, -1),    # overlaps positive -> kept
            BallSpec((9.0, 9.0), 0.5, -1),    # disjoint -> Red Plenty pruned!
        ],
        name="TestShell",
    )
    g_raw = compile_balls_to_nerve_graph(model, prune_disconnected_neg=False)
    g_pruned = compile_balls_to_nerve_graph(model, prune_disconnected_neg=True)
    assert g_pruned.n_neg == 1
    assert g_pruned.pruned_neg_count == 1
    assert len(g_pruned.nerve_edges) == 1  # pos 0 <-> neg 0

    rng = np.random.default_rng(42)
    X = rng.uniform(-10.0, 10.0, size=(2000, 2))
    ev_raw = eval_nerve_graph_cpu(g_raw, X)
    ev_pruned = eval_nerve_graph_cpu(g_pruned, X)
    assert np.array_equal(ev_raw["inside"], ev_pruned["inside"])

    # Deterministic symbolic decompile -> recompile round-trip
    dec = decompile_nerve_graph_to_math(g_pruned)
    assert "\\" in dec["text"] and r"\land" in dec["latex"]
    g_rt = compile_balls_to_nerve_graph(dec["model"])
    ev_rt = eval_nerve_graph_cpu(g_rt, X)
    assert np.array_equal(ev_pruned["inside"], ev_rt["inside"])


def test_cpu_vs_rtx3060_gpu_fp64_parity():
    model = SignedBallModel(
        pos_balls=[BallSpec((-0.5, 0.2, 0.0), 1.8, +1), BallSpec((0.8, -0.3, 0.4), 1.5, +1)],
        neg_balls=[BallSpec((0.1, 0.0, 0.1), 0.9, -1)],
    )
    g = compile_balls_to_nerve_graph(model)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(1024, 3))
    ev_cpu = eval_nerve_graph_cpu(g, X, grazing_band=0.15)
    ev_gpu = eval_nerve_graph_gpu(g, X, grazing_band=0.15, dtype=torch.float64)
    assert np.array_equal(ev_cpu["inside"], ev_gpu["inside"])
    assert np.array_equal(ev_cpu["grazing"], ev_gpu["grazing"])
    assert float(np.max(np.abs(ev_cpu["margin"] - ev_gpu["margin"]))) < 1e-12


def test_static_dimensional_typechecker_and_exact_mass_conservation():
    # Valid conserved diffusion graph
    g_diff = build_symmetric_incidence_graph(
        n_nodes=6,
        undirected_edges=[(0, 1, 1.2), (1, 2, 0.8), (2, 3, 1.5), (3, 4, 0.7), (4, 5, 1.1), (5, 0, 0.9)],
        diffusivity_D=0.5,
    )
    u0 = np.array([1.0, -0.4, 2.3, 0.1, -1.2, 0.7])
    du = g_diff.rhs(u0)
    assert abs(float(np.sum(du))) < 1e-14  # Lean Theorem 12

    # Ill-typed diffusivity dimension must raise DimensionalTypeError
    bad_g = PhysicalIncidenceGraph(
        n_nodes=2,
        edge_src=np.array([0, 1]),
        edge_dst=np.array([1, 0]),
        edge_weight=np.array([1.0, 1.0]),
        diffusivity_D=0.5,
        D_dim=DIM_MASS,  # wrong!
    )
    with pytest.raises(DimensionalTypeError):
        bad_g.verify_dimensions()

    with pytest.raises(DimensionalTypeError):
        check_dim_equal(DIM_LEN, DIM_TIME, "unit test mismatch")

    # Bipartite SIR exact conservation
    g_sir = compile_sir_to_bipartite_graph(beta=0.45, gamma=0.18)
    assert g_sir.verify_conservation() == 0.0
    traj = g_sir.simulate(np.array([0.85, 0.12, 0.03]), dt=0.05, steps=100)
    assert float(np.max(np.abs(np.sum(traj, axis=1) - 1.0))) < 1e-12


def test_cycle_witness_gate_separates_potential_from_curl():
    # Triangle graph (3 nodes, 3 edges, 1 cycle)
    g = EdgeIncidenceGraph(n_nodes=3, edges=[(0, 1), (1, 2), (2, 0)])
    B = g.coboundary_matrix()
    phi = np.array([0.2, 1.5, -0.7])
    f_pot = B @ phi
    rng = np.random.default_rng(11)
    # Pure potential + small noise -> stays inside noise ball
    r_pot = discover_hodge_field(g, f_pot + rng.normal(scale=0.05, size=3), noise_sigma=0.05)
    assert not r_pot["curl_detected"]
    assert r_pot["model_class"] == "PURE_SCALAR_POTENTIAL"

    # Strong circulation around triangle -> pierces noise ball!
    f_curl = f_pot + np.array([0.8, 0.8, 0.8])
    r_curl = discover_hodge_field(g, f_curl, noise_sigma=0.05)
    assert r_curl["curl_detected"]
    assert r_curl["model_class"] == "HODGE_POTENTIAL_PLUS_CURL"


def test_multilobe_falsification_and_active_probe():
    res = run_multilobe_active_disambiguation(
        ambient_dim=4,
        true_theta=np.array([2.2, 0.0, 0.0, 0.0]),
        prior_radius=3.0,
        excl_radius=1.4,
        probe_sigma=0.06,
        seed=7070,
    )
    assert res["greedy_in_excluded_hole"] is True
    assert res["hasa_in_excluded_hole"] is False
    assert res["hasa_correct_lobe"] is True
    assert res["hasa_active_err"] < 0.35 * res["greedy_err"]


def test_null_pure_noise_rejected_and_shell_recovered():
    rng = np.random.default_rng(1234)
    # Pure noise must be rejected
    X_tr = rng.uniform(-3.0, 3.0, size=(600, 2))
    y_tr = rng.uniform(0.0, 1.0, size=600) < 0.35
    X_va = rng.uniform(-3.0, 3.0, size=(300, 2))
    y_va = rng.uniform(0.0, 1.0, size=300) < 0.35
    r_null = discover_signed_ball_model(X_tr, y_tr, X_va, y_va, seed=1234)
    assert r_null["accepted"] is False
    assert r_null["is_null"] is True

    # Noisy concentric shell must be recovered with 1 pos + 1 neg ball
    shell = SignedBallModel([BallSpec((0.0, 0.0), 2.1, +1)], [BallSpec((0.0, 0.0), 1.15, -1)])
    g_s = compile_balls_to_nerve_graph(shell)
    X_s = rng.uniform(-3.0, 3.0, size=(900, 2))
    y_s = eval_nerve_graph_cpu(g_s, X_s)["inside"]
    X_sv = rng.uniform(-3.0, 3.0, size=(400, 2))
    y_sv = eval_nerve_graph_cpu(g_s, X_sv)["inside"]
    r_s = discover_signed_ball_model(X_s + rng.normal(scale=0.05, size=X_s.shape), y_s, X_sv, y_sv, seed=1234)
    assert r_s["accepted"] is True
    assert r_s["graph"].n_pos == 1 and r_s["graph"].n_neg == 1
    ev_te = eval_nerve_graph_gpu(r_s["graph"], X_sv)
    assert binary_iou_f1(y_sv, ev_te["inside"])["iou"] > 0.88


def test_reversible_coarse_graining_and_ood_split():
    rng = np.random.default_rng(77)
    T, N = 50, 36
    t = np.linspace(0.0, 3.0, T)
    clean = np.zeros((T, N))
    clean[:, 0:12] = np.sin(2.0 * t)[:, None]
    clean[:, 12:24] = np.cos(1.8 * t)[:, None]
    clean[:, 24:36] = np.exp(-0.5 * t)[:, None]
    train_obs = clean + rng.normal(scale=0.03, size=clean.shape)
    ood = clean.copy()
    ood[:, 0:6] += 0.9 * np.sin(3.0 * t)[:, None]
    ood[:, 6:12] -= 0.9 * np.sin(3.0 * t)[:, None]
    ood_obs = ood + rng.normal(scale=0.03, size=ood.shape)

    res = discover_reversible_coarse_graining(train_obs, ood_obs, noise_sigma=0.03, seed=77)
    assert res["k_macro_initial"] == 3
    assert res["k_macro_after_split"] == 4
    assert res["splits_triggered"] == 1
    assert res["ood_after_split_rmse"] < 0.25 * res["ood_before_split_rmse"]
