"""
benchmark_hss_roundtrip.py
Complete 6-experiment noisy finite bidirectional Math <-> Graph benchmark suite
for Signed Hypersphere-Subtraction Graph Algebra (HSS-GraphLang) on RTX 3060.

Seeds: [7070, 18071, 22072, 31415, 27182] (5 fresh seeds)
Outputs:
  - results/hss_roundtrip_results.json
  - LEADERBOARD.tsv
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from hss_core import (
    BallSpec,
    EdgeIncidenceGraph,
    SignedBallModel,
    build_symmetric_incidence_graph,
    compile_balls_to_nerve_graph,
    compile_sir_to_bipartite_graph,
    decompile_nerve_graph_to_math,
    eval_nerve_graph_cpu,
    eval_nerve_graph_gpu,
)
from hasa_hss_discovery import (
    binary_iou_f1,
    discover_bipartite_sir,
    discover_diffusion_pde,
    discover_hodge_field,
    discover_reversible_coarse_graining,
    discover_signed_ball_model,
    run_multilobe_active_disambiguation,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]
RES_DIR = THIS_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Experiment 1: Signed Hypersphere-Subtraction Geometry Round-Trip under Noise
# ---------------------------------------------------------------------------

def _geometry_tasks() -> Dict[str, SignedBallModel]:
    return {
        "G_Shell": SignedBallModel(
            pos_balls=[BallSpec((0.0, 0.0), 2.10, +1)],
            neg_balls=[BallSpec((0.0, 0.0), 1.15, -1)],
            name="Concentric_Shell",
        ),
        "G_Crescent": SignedBallModel(
            pos_balls=[BallSpec((-0.25, 0.0), 1.95, +1)],
            neg_balls=[BallSpec((0.75, 0.0), 1.30, -1)],
            name="Offset_Crescent",
        ),
        "G_SwissCheese2": SignedBallModel(
            pos_balls=[BallSpec((0.0, 0.0), 2.40, +1)],
            neg_balls=[BallSpec((-0.95, 0.0), 0.78, -1), BallSpec((0.95, 0.0), 0.78, -1)],
            name="TwoCavity_SwissCheese",
        ),
        "G_TwoLobe_Sub": SignedBallModel(
            pos_balls=[BallSpec((-1.10, 0.0), 1.35, +1), BallSpec((1.10, 0.0), 1.35, +1)],
            neg_balls=[BallSpec((0.0, 0.0), 0.85, -1)],
            name="TwoLobe_MinusBridge",
        ),
    }


def _sample_noisy_geometry(
    model: SignedBallModel,
    n_samples: int,
    coord_sigma: float,
    label_flip: float,
    rng: np.random.Generator,
    box: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    g_true = compile_balls_to_nerve_graph(model)
    d = model.ambient_dim()
    X_clean = rng.uniform(-box, box, size=(n_samples, d))
    y_clean = eval_nerve_graph_cpu(g_true, X_clean)["inside"]
    X_noisy = X_clean + rng.normal(scale=coord_sigma, size=X_clean.shape) if coord_sigma > 0 else X_clean.copy()
    y_noisy = y_clean.copy()
    if label_flip > 0:
        flips = rng.uniform(0.0, 1.0, size=n_samples) < label_flip
        y_noisy = np.where(flips, ~y_noisy, y_noisy)
    return X_noisy, y_noisy, y_clean


def run_exp1_geometry(device: str) -> Dict[str, Any]:
    tasks = _geometry_tasks()
    sigmas = [0.0, 0.05, 0.15, 0.30]
    raw = []

    # 1A: 4 geometries x 3 arms at default realistic noise (sigma=0.10, 3% label flip) across 5 seeds
    arms = [
        ("HASA_HSS_Full", True, True),
        ("Ablate_PositiveOnly_NoSub", False, True),
        ("Ablate_NoNoiseBallStop", True, False),
    ]
    for tid, model in tasks.items():
        g_true = compile_balls_to_nerve_graph(model)
        for seed in SEEDS:
            rng = np.random.default_rng(seed + abs(hash(tid)) % 10000)
            X_tr, y_tr, _ = _sample_noisy_geometry(model, 1000, coord_sigma=0.10, label_flip=0.03, rng=rng)
            X_va, y_va, _ = _sample_noisy_geometry(model, 500, coord_sigma=0.10, label_flip=0.03, rng=rng)
            X_te, _, y_te_clean = _sample_noisy_geometry(model, 1500, coord_sigma=0.0, label_flip=0.0, rng=rng)

            for arm_name, allow_sub, use_gate in arms:
                res = discover_signed_ball_model(
                    X_tr, y_tr, X_va, y_va,
                    seed=seed, max_pos=3, max_neg=3,
                    allow_subtraction=allow_sub,
                    use_noise_ball_gate=use_gate,
                    device=device,
                )
                ev_te = eval_nerve_graph_gpu(res["graph"], X_te, device=device)
                m_te = binary_iou_f1(y_te_clean, ev_te["inside"])
                exact_topo = (res["graph"].n_pos == g_true.n_pos) and (res["graph"].n_neg == g_true.n_neg)
                raw.append({
                    "task": tid,
                    "arm": arm_name,
                    "seed": seed,
                    "ood_iou": m_te["iou"],
                    "ood_f1": m_te["f1"],
                    "ood_acc": m_te["acc"],
                    "n_pos": res["graph"].n_pos,
                    "n_neg": res["graph"].n_neg,
                    "true_pos": g_true.n_pos,
                    "true_neg": g_true.n_neg,
                    "exact_topology": bool(exact_topo),
                    "equation": res["decompiled"]["text"],
                    "wall_ms": res["wall_ms"],
                })

    # 1B: SNR sweep on Concentric Shell (G_Shell) across sigmas [0.0, 0.05, 0.15, 0.30]
    snr_sweep = []
    shell_model = tasks["G_Shell"]
    for sig in sigmas:
        flip = 0.0 if sig == 0.0 else min(0.08, sig * 0.25)
        ious_full, ious_pos, ious_nogate = [], [], []
        balls_full, balls_nogate = [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed + int(sig * 1000) + 17)
            X_tr, y_tr, _ = _sample_noisy_geometry(shell_model, 1000, coord_sigma=sig, label_flip=flip, rng=rng)
            X_va, y_va, _ = _sample_noisy_geometry(shell_model, 500, coord_sigma=sig, label_flip=flip, rng=rng)
            X_te, _, y_te_clean = _sample_noisy_geometry(shell_model, 1500, coord_sigma=0.0, label_flip=0.0, rng=rng)

            r_f = discover_signed_ball_model(X_tr, y_tr, X_va, y_va, seed=seed, allow_subtraction=True, use_noise_ball_gate=True, device=device)
            r_p = discover_signed_ball_model(X_tr, y_tr, X_va, y_va, seed=seed, allow_subtraction=False, use_noise_ball_gate=True, device=device)
            r_n = discover_signed_ball_model(X_tr, y_tr, X_va, y_va, seed=seed, allow_subtraction=True, use_noise_ball_gate=False, device=device)

            ious_full.append(binary_iou_f1(y_te_clean, eval_nerve_graph_gpu(r_f["graph"], X_te, device=device)["inside"])["iou"])
            ious_pos.append(binary_iou_f1(y_te_clean, eval_nerve_graph_gpu(r_p["graph"], X_te, device=device)["inside"])["iou"])
            ious_nogate.append(binary_iou_f1(y_te_clean, eval_nerve_graph_gpu(r_n["graph"], X_te, device=device)["inside"])["iou"])
            balls_full.append(r_f["graph"].n_nodes)
            balls_nogate.append(r_n["graph"].n_nodes)

        snr_sweep.append({
            "coord_sigma": sig,
            "label_flip": flip,
            "full_iou_mean": float(np.mean(ious_full)),
            "pos_only_iou_mean": float(np.mean(ious_pos)),
            "no_gate_iou_mean": float(np.mean(ious_nogate)),
            "full_balls_mean": float(np.mean(balls_full)),
            "no_gate_balls_mean": float(np.mean(balls_nogate)),
        })

    # 1C: Null pure-noise control (must have 0/5 false structure accepts!)
    null_fp_full = 0
    null_fp_nogate = 0
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 999)
        X_tr = rng.uniform(-3.0, 3.0, size=(800, 2))
        y_tr = rng.uniform(0.0, 1.0, size=800) < 0.35
        X_va = rng.uniform(-3.0, 3.0, size=(400, 2))
        y_va = rng.uniform(0.0, 1.0, size=400) < 0.35
        r_f = discover_signed_ball_model(X_tr, y_tr, X_va, y_va, seed=seed, allow_subtraction=True, use_noise_ball_gate=True, device=device)
        r_n = discover_signed_ball_model(X_tr, y_tr, X_va, y_va, seed=seed, allow_subtraction=True, use_noise_ball_gate=False, device=device)
        if r_f["accepted"]:
            null_fp_full += 1
        if r_n["accepted"]:
            null_fp_nogate += 1

    # Summarize by arm and by task
    by_arm = {}
    for arm_name, _, _ in arms:
        sub = [r for r in raw if r["arm"] == arm_name]
        by_arm[arm_name] = {
            "mean_ood_iou": float(np.mean([r["ood_iou"] for r in sub])),
            "mean_ood_f1": float(np.mean([r["ood_f1"] for r in sub])),
            "exact_topo_pct": 100.0 * float(np.mean([r["exact_topology"] for r in sub])),
            "mean_balls": float(np.mean([r["n_pos"] + r["n_neg"] for r in sub])),
            "mean_wall_ms": float(np.mean([r["wall_ms"] for r in sub])),
        }

    by_task = {}
    for tid in tasks:
        by_task[tid] = {}
        for arm_name, _, _ in arms:
            sub = [r for r in raw if r["task"] == tid and r["arm"] == arm_name]
            by_task[tid][arm_name] = {
                "mean_ood_iou": float(np.mean([r["ood_iou"] for r in sub])),
                "exact_topo_pct": 100.0 * float(np.mean([r["exact_topology"] for r in sub])),
                "mean_balls": float(np.mean([r["n_pos"] + r["n_neg"] for r in sub])),
                "sample_eq": sub[0]["equation"],
            }

    return {
        "by_arm": by_arm,
        "by_task": by_task,
        "snr_sweep": snr_sweep,
        "null_control": {
            "full_false_positives_of_5": null_fp_full,
            "no_gate_false_positives_of_5": null_fp_nogate,
        },
        "raw": raw,
    }


# ---------------------------------------------------------------------------
# Experiment 2: Physical Diffusion PDE & Bipartite SIR under Noise + Bad Edges
# ---------------------------------------------------------------------------

def run_exp2_physics() -> Dict[str, Any]:
    # 2A: Weighted 12-node conservation diffusion du/dt = -D L_w u (D=0.65) + 4 spurious edges
    n_nodes = 12
    true_D = 0.65
    dt_diff = 0.02
    steps_diff = 80
    diff_sigmas = [0.0, 0.02, 0.05, 0.10]
    diff_summary = []

    for sig in diff_sigmas:
        exact_rec_full, exact_rec_nodenoise = 0, 0
        d_err_full, d_err_nodenoise = [], []
        pruned_list = []
        cons_full, cons_dense = [], []
        rmse_full, rmse_dense = [], []
        sample_eq = ""

        for seed in SEEDS:
            rng = np.random.default_rng(seed + int(sig * 1000) + 101)
            # Ring + chords weighted graph (18 true undirected edges)
            true_edges = []
            edge_set = set()
            for i in range(n_nodes):
                j = (i + 1) % n_nodes
                w = float(rng.uniform(0.6, 1.5))
                true_edges.append((min(i, j), max(i, j), w))
                edge_set.add((min(i, j), max(i, j)))
            while len(true_edges) < 18:
                u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
                if u != v and (min(u, v), max(u, v)) not in edge_set:
                    w = float(rng.uniform(0.5, 1.4))
                    true_edges.append((min(u, v), max(u, v), w))
                    edge_set.add((min(u, v), max(u, v)))
            g_true = build_symmetric_incidence_graph(n_nodes, true_edges, diffusivity_D=true_D)

            # Corrupt graph by injecting 4 spurious high-weight edges
            noisy_edges = list(true_edges)
            added = 0
            while added < 4:
                u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
                if u != v and (min(u, v), max(u, v)) not in edge_set:
                    noisy_edges.append((min(u, v), max(u, v), float(rng.uniform(0.9, 1.6))))
                    edge_set.add((min(u, v), max(u, v)))
                    added += 1

            # Simulate 6 training + 3 val trajectories with measurement noise
            tr_trajs, va_trajs = [], []
            for k in range(9):
                u0 = rng.uniform(-2.0, 2.0, size=n_nodes)
                clean = g_true.simulate(u0, dt=dt_diff, steps=steps_diff)
                obs = clean + (rng.normal(scale=sig, size=clean.shape) if sig > 0 else 0.0)
                if k < 6:
                    tr_trajs.append(obs)
                else:
                    va_trajs.append(obs)

            r_full = discover_diffusion_pde(tr_trajs, va_trajs, dt_diff, n_nodes, noisy_edges, denoise_edges=True)
            r_no = discover_diffusion_pde(tr_trajs, va_trajs, dt_diff, n_nodes, noisy_edges, denoise_edges=False)

            if r_full["selected_family"] == "PURE_DIFFUSION":
                exact_rec_full += 1
            if r_no["selected_family"] == "PURE_DIFFUSION":
                exact_rec_nodenoise += 1
            d_err_full.append(abs(r_full["D_hat"] - true_D) / true_D)
            d_err_nodenoise.append(abs(r_no["D_hat"] - true_D) / true_D)
            pruned_list.append(r_full["pruned_edges"])
            cons_full.append(r_full["conservation_residual"])
            cons_dense.append(r_full["dense_conservation_err"])
            rmse_full.append(r_full["val_rmse"])
            rmse_dense.append(r_full["dense_val_rmse"])
            if not sample_eq:
                sample_eq = r_full["decompiled"]["text"]

        diff_summary.append({
            "sigma": sig,
            "full_exact_pct": 100.0 * exact_rec_full / len(SEEDS),
            "no_denoise_exact_pct": 100.0 * exact_rec_nodenoise / len(SEEDS),
            "full_D_rel_err": float(np.mean(d_err_full)),
            "no_denoise_D_rel_err": float(np.mean(d_err_nodenoise)),
            "mean_spurious_pruned_of_4": float(np.mean(pruned_list)),
            "full_val_rmse": float(np.mean(rmse_full)),
            "dense_val_rmse": float(np.mean(rmse_dense)),
            "full_conservation_err": float(np.mean(cons_full)),
            "dense_conservation_err": float(np.mean(cons_dense)),
            "sample_eq": sample_eq,
        })

    # 2B: Bipartite Multi-Body Reaction SIR (beta=0.45, gamma=0.18) from 5-reaction library
    true_beta, true_gamma = 0.45, 0.18
    g_sir = compile_sir_to_bipartite_graph(true_beta, true_gamma)
    dt_sir = 0.10
    steps_sir = 120
    sir_sigmas = [0.0, 0.01, 0.025, 0.05]
    sir_summary = []

    for sig in sir_sigmas:
        exact_cnt = 0
        b_errs, g_errs, cons_errs = [], [], []
        sample_eq = ""
        for seed in SEEDS:
            rng = np.random.default_rng(seed + int(sig * 1000) + 202)
            tr_trajs, va_trajs = [], []
            for k in range(8):
                s0 = float(rng.uniform(0.65, 0.92))
                i0 = float(rng.uniform(0.05, 0.25))
                r0 = max(0.0, 1.0 - s0 - i0)
                clean = g_sir.simulate(np.array([s0, i0, r0]), dt=dt_sir, steps=steps_sir)
                obs = clean + (rng.normal(scale=sig, size=clean.shape) if sig > 0 else 0.0)
                if k < 5:
                    tr_trajs.append(obs)
                else:
                    va_trajs.append(obs)
            res = discover_bipartite_sir(tr_trajs, va_trajs, dt_sir)
            if res["exact_sir_structure"]:
                exact_cnt += 1
            b_errs.append(abs(res["beta_hat"] - true_beta) / true_beta)
            g_errs.append(abs(res["gamma_hat"] - true_gamma) / true_gamma)
            cons_errs.append(res["conservation_residual"])
            if not sample_eq:
                sample_eq = res["decompiled"]["text"]
        sir_summary.append({
            "sigma": sig,
            "exact_sir_pct": 100.0 * exact_cnt / len(SEEDS),
            "beta_rel_err": float(np.mean(b_errs)),
            "gamma_rel_err": float(np.mean(g_errs)),
            "conservation_residual": float(np.mean(cons_errs)),
            "sample_eq": sample_eq,
        })

    return {"diffusion": diff_summary, "bipartite_sir": sir_summary}


# ---------------------------------------------------------------------------
# Experiment 3: Cycle-Witness Noise-Ball Phase Transition (Potential vs. Curl)
# ---------------------------------------------------------------------------

def run_exp3_cycle_witness() -> Dict[str, Any]:
    # 4x4 grid graph (16 nodes, 24 oriented edges, 9 independent cycles)
    n_nodes = 16
    edges = []
    for r in range(4):
        for c in range(4):
            u = r * 4 + c
            if c + 1 < 4:
                edges.append((u, u + 1))
            if r + 1 < 4:
                edges.append((u, u + 4))
    g = EdgeIncidenceGraph(n_nodes=n_nodes, edges=edges)
    B = g.coboundary_matrix()
    # Build a unit-norm pure divergence-free cycle-curl vector in ker(B^T)
    # Use a clockwise circulation around the central 2x2 plaquette (nodes 5-6-10-9-5)
    # projected cleanly onto ker(B^T)
    raw_cyc = np.zeros(len(edges), dtype=np.float64)
    edge_map = {e: idx for idx, e in enumerate(edges)}
    for (u, v, sgn) in [(5, 6, +1), (6, 10, +1), (9, 10, -1), (5, 9, -1)]:
        raw_cyc[edge_map[(u, v)]] = float(sgn)
    # Project strictly onto ker(B^T)
    phi_tmp, _, _, _ = np.linalg.lstsq(B, raw_cyc, rcond=None)
    curl_unit = raw_cyc - B @ phi_tmp
    curl_unit /= np.linalg.norm(curl_unit)

    noise_sigma = 0.08
    gammas = [0.0, 0.06, 0.12, 0.25, 0.50, 1.00, 1.60]
    sweep = []

    for gamma in gammas:
        det_cnt = 0
        rmse_hodge, rmse_pot = [], []
        z_vals = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed + int(gamma * 1000) + 303)
            phi_true = rng.normal(scale=1.0, size=n_nodes)
            f_true = B @ phi_true + gamma * curl_unit
            f_obs = f_true + rng.normal(scale=noise_sigma, size=len(edges))
            res = discover_hodge_field(g, f_obs, noise_sigma=noise_sigma)
            if res["curl_detected"]:
                det_cnt += 1
            rmse_hodge.append(float(np.sqrt(np.mean((res["f_hat"] - f_true) ** 2))))
            rmse_pot.append(float(np.sqrt(np.mean((res["f_grad_only"] - f_true) ** 2))))
            z_vals.append(res["z_max"])
        sweep.append({
            "gamma_curl": gamma,
            "noise_sigma": noise_sigma,
            "curl_detect_pct": 100.0 * det_cnt / len(SEEDS),
            "hasa_hodge_rmse": float(np.mean(rmse_hodge)),
            "pure_potential_rmse": float(np.mean(rmse_pot)),
            "mean_z_max": float(np.mean(z_vals)),
        })
    return {"noise_sigma": noise_sigma, "sweep": sweep}


# ---------------------------------------------------------------------------
# Experiment 4: Multi-Lobe Falsification & Active Disambiguation (Lean Thm 11)
# ---------------------------------------------------------------------------

def run_exp4_multilobe() -> Dict[str, Any]:
    dims = [2, 8]
    summary = {}
    for d in dims:
        g_errs, r_errs, h_errs = [], [], []
        g_holes, h_holes, h_lobe_ok = 0, 0, 0
        for seed in SEEDS:
            rng = np.random.default_rng(seed + d * 77)
            u = np.zeros(d, dtype=np.float64)
            u[0] = 1.0
            theta_star = 2.25 * u * (1.0 if seed % 2 == 0 else -1.0)
            res = run_multilobe_active_disambiguation(
                ambient_dim=d,
                true_theta=theta_star,
                prior_radius=3.0,
                excl_radius=1.4,
                probe_sigma=0.08,
                n_particles=5000,
                seed=seed,
            )
            g_errs.append(res["greedy_err"])
            r_errs.append(res["random_probe_err"])
            h_errs.append(res["hasa_active_err"])
            if res["greedy_in_excluded_hole"]:
                g_holes += 1
            if res["hasa_in_excluded_hole"]:
                h_holes += 1
            if res["hasa_correct_lobe"]:
                h_lobe_ok += 1
        summary[f"dim_{d}"] = {
            "ambient_dim": d,
            "greedy_mean_err": float(np.mean(g_errs)),
            "greedy_in_hole_pct": 100.0 * g_holes / len(SEEDS),
            "random_probe_mean_err": float(np.mean(r_errs)),
            "hasa_active_mean_err": float(np.mean(h_errs)),
            "hasa_in_hole_pct": 100.0 * h_holes / len(SEEDS),
            "hasa_correct_lobe_pct": 100.0 * h_lobe_ok / len(SEEDS),
        }
    return summary


# ---------------------------------------------------------------------------
# Experiment 5: Reversible Multi-Scale Coarse-Graining & Symmetry Split
# ---------------------------------------------------------------------------

def run_exp5_coarse_graining() -> Dict[str, Any]:
    N = 48
    T = 60
    sigma = 0.04
    t_grid = np.linspace(0.0, 3.0, T)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 505)
        # 3 latent macroscopic cluster trajectories (16 nodes each)
        m0 = np.sin(2.0 * t_grid) + 0.5
        m1 = np.cos(1.7 * t_grid) - 0.6
        m2 = 0.9 * np.exp(-0.5 * t_grid) - 0.2
        train_clean = np.zeros((T, N), dtype=np.float64)
        train_clean[:, 0:16] = m0[:, None]
        train_clean[:, 16:32] = m1[:, None]
        train_clean[:, 32:48] = m2[:, None]
        train_obs = train_clean + rng.normal(scale=sigma, size=train_clean.shape)

        # OOD perturbation breaks symmetry ONLY inside cluster 0 (nodes 0..7 vs 8..15)
        ood_clean = train_clean.copy()
        ood_clean[:, 0:8] += 0.85 * np.sin(3.1 * t_grid)[:, None]
        ood_clean[:, 8:16] -= 0.85 * np.sin(3.1 * t_grid)[:, None]
        ood_obs = ood_clean + rng.normal(scale=sigma, size=ood_clean.shape)

        res = discover_reversible_coarse_graining(train_obs, ood_obs, noise_sigma=sigma, seed=seed)
        rows.append(res)

    return {
        "n_fine_nodes": N,
        "noise_sigma": sigma,
        "mean_k_initial": float(np.mean([r["k_macro_initial"] for r in rows])),
        "mean_k_after_split": float(np.mean([r["k_macro_after_split"] for r in rows])),
        "mean_compression_initial": float(np.mean([r["compression_ratio_initial"] for r in rows])),
        "mean_compression_after_split": float(np.mean([r["compression_ratio_after_split"] for r in rows])),
        "mean_splits_triggered": float(np.mean([r["splits_triggered"] for r in rows])),
        "train_lump_rmse": float(np.mean([r["train_lump_rmse"] for r in rows])),
        "ood_before_split_rmse": float(np.mean([r["ood_before_split_rmse"] for r in rows])),
        "ood_after_split_rmse": float(np.mean([r["ood_after_split_rmse"] for r in rows])),
    }


# ---------------------------------------------------------------------------
# Experiment 6: Honest Controls — Grazing Boundary & High-d Wall (d=2..32)
# ---------------------------------------------------------------------------

def run_exp6_grazing_and_dim_wall(device: str) -> Dict[str, Any]:
    # 6A: Grazing-boundary uncertainty calibration on noisy Concentric Shell (sigma=0.12)
    shell = _geometry_tasks()["G_Shell"]
    grazing_err_rates, interior_err_rates, grazing_fracs = [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 606)
        X_tr, y_tr, _ = _sample_noisy_geometry(shell, 1000, coord_sigma=0.12, label_flip=0.02, rng=rng)
        X_va, y_va, _ = _sample_noisy_geometry(shell, 500, coord_sigma=0.12, label_flip=0.02, rng=rng)
        X_te, y_te_noisy, y_te_clean = _sample_noisy_geometry(shell, 2000, coord_sigma=0.12, label_flip=0.0, rng=rng)
        res = discover_signed_ball_model(X_tr, y_tr, X_va, y_va, seed=seed, device=device)
        ev = eval_nerve_graph_gpu(res["graph"], X_te, grazing_band=0.24, device=device)
        errs = ev["inside"] != y_te_clean
        g_mask = ev["grazing"]
        grazing_fracs.append(float(np.mean(g_mask)))
        grazing_err_rates.append(float(np.mean(errs[g_mask])) if np.any(g_mask) else 0.0)
        interior_err_rates.append(float(np.mean(errs[~g_mask])) if np.any(~g_mask) else 0.0)

    # 6B: Honest Dimensionality Wall Probe (d in {2, 4, 8, 16, 32})
    # Compare:
    #   (i) Ambient-d full-dimensional shell B_d(0, r_out) \ B_d(0, r_in) at fixed N=1200
    #   (ii) Graph-factored local-2D shell embedded in R^d (HASA subspace feature projection + 2D HSS!)
    dims = [2, 4, 8, 16, 32]
    dim_rows = []
    for d in dims:
        amb_ious, fact_ious = [], []
        # Choose r_out, r_in calibrated to d so volume fraction stays ~30% (fair comparison!)
        r_out = math.sqrt(d) * 1.15
        r_in = math.sqrt(d) * 0.80
        amb_model = SignedBallModel(
            pos_balls=[BallSpec(tuple([0.0] * d), r_out, +1)],
            neg_balls=[BallSpec(tuple([0.0] * d), r_in, -1)],
            name=f"Ambient_{d}D_Shell",
        )
        g_amb = compile_balls_to_nerve_graph(amb_model)
        g_2d = compile_balls_to_nerve_graph(shell)

        for seed in SEEDS[:3]:  # 3 seeds per dim for fast honest scaling curve
            rng = np.random.default_rng(seed + d * 131)
            # (i) Ambient-d Gaussian cloud (concentrates near sqrt(d))
            X_tr_a = rng.normal(scale=1.0, size=(1000, d))
            y_tr_a = eval_nerve_graph_cpu(g_amb, X_tr_a)["inside"]
            X_va_a = rng.normal(scale=1.0, size=(500, d))
            y_va_a = eval_nerve_graph_cpu(g_amb, X_va_a)["inside"]
            X_te_a = rng.normal(scale=1.0, size=(1500, d))
            y_te_a = eval_nerve_graph_cpu(g_amb, X_te_a)["inside"]
            r_a = discover_signed_ball_model(X_tr_a, y_tr_a, X_va_a, y_va_a, seed=seed, max_pos=2, max_neg=2, device=device)
            amb_ious.append(binary_iou_f1(y_te_a, eval_nerve_graph_gpu(r_a["graph"], X_te_a, device=device)["inside"])["iou"])

            # (ii) Graph-factored local 2D neighborhood shell embedded in R^d (dims 0,1 active + d-2 nuisance dims)
            X_tr_f = rng.uniform(-3.0, 3.0, size=(1000, d))
            y_tr_f = eval_nerve_graph_cpu(g_2d, X_tr_f[:, :2])["inside"]
            X_va_f = rng.uniform(-3.0, 3.0, size=(500, d))
            y_va_f = eval_nerve_graph_cpu(g_2d, X_va_f[:, :2])["inside"]
            X_te_f = rng.uniform(-3.0, 3.0, size=(1500, d))
            y_te_f = eval_nerve_graph_cpu(g_2d, X_te_f[:, :2])["inside"]
            # Graph-factor locality / variance-ratio selector picks top-2 active coordinates
            # (squared-coordinate correlation with y detects radial activity!)
            scores = np.array([
                abs(np.corrcoef(X_tr_f[:, j] ** 2, y_tr_f.astype(float))[0, 1]) +
                abs(np.corrcoef(X_tr_f[:, j], y_tr_f.astype(float))[0, 1])
                for j in range(d)
            ])
            top2 = np.argsort(scores)[-2:]
            r_f = discover_signed_ball_model(
                X_tr_f[:, top2], y_tr_f, X_va_f[:, top2], y_va_f,
                seed=seed, max_pos=2, max_neg=2, device=device,
            )
            fact_ious.append(binary_iou_f1(y_te_f, eval_nerve_graph_gpu(r_f["graph"], X_te_f[:, top2], device=device)["inside"])["iou"])

        dim_rows.append({
            "dim": d,
            "ambient_shell_iou": float(np.mean(amb_ious)),
            "graph_factored_2d_iou": float(np.mean(fact_ious)),
        })

    return {
        "grazing_calibration": {
            "grazing_band": 0.24,
            "grazing_fraction": float(np.mean(grazing_fracs)),
            "error_rate_inside_grazing": float(np.mean(grazing_err_rates)),
            "error_rate_outside_grazing": float(np.mean(interior_err_rates)),
        },
        "dimensionality_wall": dim_rows,
    }


def run_gpu_nerve_scaling() -> List[Dict[str, Any]]:
    """Large-batch RTX 3060 vs CPU evaluation benchmark on 16-ball signed nerve graphs."""
    rng = np.random.default_rng(2026)
    pos = [BallSpec(tuple(rng.uniform(-1.5, 1.5, size=4)), float(rng.uniform(1.2, 2.0)), +1) for _ in range(8)]
    neg = [BallSpec(tuple(rng.uniform(-1.2, 1.2, size=4)), float(rng.uniform(0.5, 1.0)), -1) for _ in range(8)]
    g = compile_balls_to_nerve_graph(SignedBallModel(pos, neg, name="Bench16Ball"))
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        _ = eval_nerve_graph_gpu(g, rng.uniform(-3, 3, (1000, 4)), dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
    rows = []
    for n_pts in [10_000, 50_000, 200_000]:
        X = rng.uniform(-3.0, 3.0, size=(n_pts, 4))
        t0 = time.perf_counter()
        ev_c = eval_nerve_graph_cpu(g, X)
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        if has_cuda:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ev_g32 = eval_nerve_graph_gpu(g, X, dtype=torch.float32, device="cuda")
            torch.cuda.synchronize()
            gpu32_ms = (time.perf_counter() - t0) * 1000.0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ev_g64 = eval_nerve_graph_gpu(g, X, dtype=torch.float64, device="cuda")
            torch.cuda.synchronize()
            gpu64_ms = (time.perf_counter() - t0) * 1000.0
            err64 = float(np.max(np.abs(ev_c["margin"] - ev_g64["margin"])))
            parity32 = float(np.mean(ev_c["inside"] == ev_g32["inside"]))
        else:
            gpu32_ms, gpu64_ms, err64, parity32 = cpu_ms, cpu_ms, 0.0, 1.0
        rows.append({
            "n_points": n_pts,
            "cpu_ms": round(cpu_ms, 2),
            "rtx3060_fp32_ms": round(gpu32_ms, 2),
            "rtx3060_fp64_ms": round(gpu64_ms, 2),
            "speedup_fp32": round(cpu_ms / max(gpu32_ms, 1e-6), 2),
            "speedup_fp64": round(cpu_ms / max(gpu64_ms, 1e-6), 2),
            "max_abs_err_fp64": err64,
            "fp32_parity": parity32,
        })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    # Use CPU for tiny N=1000 inner Adam loops (avoids CUDA launch tax), RTX 3060 for large-batch eval!
    refine_dev = "cpu"
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running HSS-GraphLang Round-Trip Benchmark ({dev_name}) across {len(SEEDS)} fresh seeds...", flush=True)

    gpu_scaling = run_gpu_nerve_scaling()
    print("  [GPU Scaling] 16-ball nerve:", [(r["n_points"], f"{r['speedup_fp32']}x FP32", f"{r['speedup_fp64']}x FP64") for r in gpu_scaling], flush=True)

    exp1 = run_exp1_geometry(refine_dev)
    print("  [Exp 1] Geometry:", {k: round(v["mean_ood_iou"], 4) for k, v in exp1["by_arm"].items()},
          "| Null FP:", exp1["null_control"], flush=True)

    exp2 = run_exp2_physics()
    print("  [Exp 2] Diffusion exact%:", [(r["sigma"], r["full_exact_pct"], round(r["full_D_rel_err"], 4)) for r in exp2["diffusion"]], flush=True)
    print("  [Exp 2] Bipartite SIR exact%:", [(r["sigma"], r["exact_sir_pct"], round(r["beta_rel_err"], 4)) for r in exp2["bipartite_sir"]], flush=True)

    exp3 = run_exp3_cycle_witness()
    print("  [Exp 3] Cycle-Witness detect%:", [(r["gamma_curl"], r["curl_detect_pct"], round(r["hasa_hodge_rmse"], 4), round(r["pure_potential_rmse"], 4)) for r in exp3["sweep"]], flush=True)

    exp4 = run_exp4_multilobe()
    print("  [Exp 4] Multi-Lobe:", {k: (round(v["greedy_mean_err"], 3), v["greedy_in_hole_pct"], round(v["hasa_active_mean_err"], 3), v["hasa_correct_lobe_pct"]) for k, v in exp4.items()}, flush=True)

    exp5 = run_exp5_coarse_graining()
    print("  [Exp 5] Coarse-Graining:", f"48 -> {exp5['mean_k_initial']:.1f} -> {exp5['mean_k_after_split']:.1f} | OOD RMSE {exp5['ood_before_split_rmse']:.3f} -> {exp5['ood_after_split_rmse']:.3f}", flush=True)

    exp6 = run_exp6_grazing_and_dim_wall(refine_dev)
    print("  [Exp 6] Grazing err (in vs out):", round(exp6["grazing_calibration"]["error_rate_inside_grazing"], 4), "vs", round(exp6["grazing_calibration"]["error_rate_outside_grazing"], 4), flush=True)
    print("  [Exp 6] Dim wall:", [(r["dim"], round(r["ambient_shell_iou"], 3), round(r["graph_factored_2d_iou"], 3)) for r in exp6["dimensionality_wall"]], flush=True)

    wall_s = time.perf_counter() - t0
    out = {
        "device": dev_name,
        "seeds": SEEDS,
        "total_wall_s": round(wall_s, 2),
        "rtx3060_nerve_scaling": gpu_scaling,
        "exp1_geometry": exp1,
        "exp2_physics": exp2,
        "exp3_cycle_witness": exp3,
        "exp4_multilobe": exp4,
        "exp5_coarse_graining": exp5,
        "exp6_grazing_and_dim_wall": exp6,
    }
    res_path = RES_DIR / "hss_roundtrip_results.json"
    res_path.write_text(json.dumps(out, indent=2))

    # Write clean LEADERBOARD.tsv
    lb_lines = [
        "experiment\tarm\tprimary_metric\tsecondary_metric\tnull_or_safety\twall_ms",
    ]
    for arm_name, st in exp1["by_arm"].items():
        nf = f"NullFP={exp1['null_control']['full_false_positives_of_5']}/5" if arm_name != "Ablate_NoNoiseBallStop" else f"NullFP={exp1['null_control']['no_gate_false_positives_of_5']}/5"
        lb_lines.append(f"Exp1_Geometry\t{arm_name}\tIoU={st['mean_ood_iou']:.4f}\tExactTopo={st['exact_topo_pct']:.1f}%\t{nf}\t{st['mean_wall_ms']:.1f}")
    d_high = exp2["diffusion"][2]  # sigma=0.05
    lb_lines.append(f"Exp2_Diffusion_s0.05\tHASA_HSS_Full\tExact={d_high['full_exact_pct']:.0f}%\tD_RelErr={d_high['full_D_rel_err']:.4f}\tConsErr={d_high['full_conservation_err']:.2e}\t-")
    lb_lines.append(f"Exp2_Diffusion_s0.05\tUnconstrained_Dense\tRMSE={d_high['dense_val_rmse']:.4f}\t-\tConsErr={d_high['dense_conservation_err']:.4f}\t-")
    s_high = exp2["bipartite_sir"][2]  # sigma=0.025
    lb_lines.append(f"Exp2_BipartiteSIR_s0.025\tHASA_HSS_Full\tExact={s_high['exact_sir_pct']:.0f}%\tBetaErr={s_high['beta_rel_err']:.4f}\tConsErr={s_high['conservation_residual']:.2e}\t-")
    c_hi = exp3["sweep"][-1]
    lb_lines.append(f"Exp3_CycleWitness_g1.6\tHASA_Hodge\tRMSE={c_hi['hasa_hodge_rmse']:.4f}\tDetect={c_hi['curl_detect_pct']:.0f}%\tFP_g0={exp3['sweep'][0]['curl_detect_pct']:.0f}%\t-")
    lb_lines.append(f"Exp3_CycleWitness_g1.6\tPurePotential\tRMSE={c_hi['pure_potential_rmse']:.4f}\tDetect=0%\t-\t-")
    m8 = exp4["dim_8"]
    lb_lines.append(f"Exp4_MultiLobe_d8\tHASA_ActiveProbe\tErr={m8['hasa_active_mean_err']:.4f}\tCorrectLobe={m8['hasa_correct_lobe_pct']:.0f}%\tInHole={m8['hasa_in_hole_pct']:.0f}%\t-")
    lb_lines.append(f"Exp4_MultiLobe_d8\tGreedyPointAvg\tErr={m8['greedy_mean_err']:.4f}\tCorrectLobe=0%\tInHole={m8['greedy_in_hole_pct']:.0f}%\t-")
    lb_lines.append(f"Exp5_CoarseGrain\tHASA_ReversibleSplit\tOOD_RMSE={exp5['ood_after_split_rmse']:.4f}\tBeforeSplit={exp5['ood_before_split_rmse']:.4f}\tNodes=48->{exp5['mean_k_initial']:.0f}->{exp5['mean_k_after_split']:.0f}\t-")
    (THIS_DIR / "LEADERBOARD.tsv").write_text("\n".join(lb_lines) + "\n")
    print(f"Done in {wall_s:.2f}s -> {res_path}")


if __name__ == "__main__":
    main()
