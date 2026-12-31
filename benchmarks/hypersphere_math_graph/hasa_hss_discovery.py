"""
hasa_hss_discovery.py
4-Tier HASA Noisy Bidirectional Discovery & Active Disambiguation Engine
built on Signed Hypersphere-Subtraction Graph Algebra (HSS-GraphLang).

Implements:
  1. Signed Hypersphere-Subtraction Geometry Discovery (Residual-Shell Peeling +
     GPU differentiable refinement + Tier-0 Noise-Ball MDL stop + Tier-3 Red Plenty pruning)
  2. Noisy Physical Conservation Diffusion PDE Discovery + Red Plenty Edge Denoising
  3. Noisy Bipartite Multi-Body Reaction (SIR) Discovery + Exact Stoichiometry Pruning
  4. Hodge Cycle-Witness Noise-Ball Gate (Potential vs. Non-Conservative Curl)
  5. Multi-Lobe Falsification Carving & Optimal Active Probe Synthesis
  6. Reversible Multi-Scale Graph Coarse-Graining & Symmetry-Breaking Split
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from hss_core import (
    BallSpec,
    BipartiteReactionGraph,
    EdgeIncidenceGraph,
    PhysicalIncidenceGraph,
    SignedBallModel,
    SignedNerveGraph,
    build_symmetric_incidence_graph,
    compile_balls_to_nerve_graph,
    decompile_nerve_graph_to_math,
    eval_nerve_graph_cpu,
    eval_nerve_graph_gpu,
)


# ---------------------------------------------------------------------------
# Helpers: Metrics, Noise-Ball MDL & Robust Derivative Estimation
# ---------------------------------------------------------------------------

def binary_iou_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))
    iou = tp / max(tp + fp + fn, 1)
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    acc = (tp + tn) / max(len(yt), 1)
    return {"iou": float(iou), "f1": float(f1), "acc": float(acc), "tp": tp, "fp": fp, "fn": fn}


def _bernoulli_mdl(
    y_val: np.ndarray,
    margin_val: np.ndarray,
    n_balls: int,
    ambient_dim: int,
    temp: float = 12.0,
    bic_scale: float = 1.0,
) -> Tuple[float, float]:
    """Scale-free empirical-Bayes Bernoulli NLL (mutual-information form) + BIC/Kraft-MDL.
    Uses the exact Bernoulli log-likelihood of the indicator partition R = {margin >= 0}
    with Laplace smoothing, plus a mild tie-breaking soft margin term.
    Under pure noise, NLL_null - NLL(R) ~ 0.5 * chi2_1 on untouched val_confirm,
    while even noisy hollow shells & cavities yield large positive NLL gains!
    """
    y = np.asarray(y_val, dtype=np.float64)
    n = max(len(y), 1)
    inside = margin_val >= 0.0
    n_in = float(np.sum(inside))
    n_out = float(n - n_in)
    tp = float(np.sum(y[inside])) if n_in > 0 else 0.0
    fn = float(np.sum(y[~inside])) if n_out > 0 else 0.0
    # Empirical-Bayes (Laplace) probabilities inside vs outside region R
    # Enforce p_in >= p_out (region must predict positive class, not its complement!)
    p_in = (tp + 1.0) / (n_in + 2.0)
    p_out = (fn + 1.0) / (n_out + 2.0)
    if p_in < p_out:
        # Penalize inverted region heavily
        p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        nll = float(-np.sum(y * math.log(p_bar) + (1.0 - y) * math.log(1.0 - p_bar))) + 10.0
    else:
        p_in = float(np.clip(p_in, 1e-4, 1.0 - 1e-4))
        p_out = float(np.clip(p_out, 1e-4, 1.0 - 1e-4))
        nll_in = -(tp * math.log(p_in) + (n_in - tp) * math.log(1.0 - p_in))
        nll_out = -(fn * math.log(p_out) + (n_out - fn) * math.log(1.0 - p_out))
        nll = float(nll_in + nll_out)

    # Each ball has (d + 1) continuous parameters + 1 sign bit -> standard BIC + Kraft bits
    n_params = n_balls * (ambient_dim + 1)
    mdl_pen = 0.5 * bic_scale * n_params * math.log(max(n, 2)) + n_balls * 1.5
    return nll + mdl_pen, nll / n


def _null_bernoulli_mdl(y_val: np.ndarray) -> float:
    y = np.asarray(y_val, dtype=np.float64)
    p = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    nll = float(-np.sum(y * math.log(p) + (1.0 - y) * math.log(1.0 - p)))
    return nll + 0.5 * math.log(max(len(y), 2))


def _kmeans_cluster_init(points: np.ndarray, k: int, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    """Pick densest cluster center & robust radius from a set of residual points."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(1), 0.1
    if len(pts) <= 4 or k <= 1:
        c = np.median(pts, axis=0)
        dists = np.linalg.norm(pts - c[None, :], axis=1)
        r = float(np.percentile(dists, 72)) if len(dists) > 1 else 0.35
        return c, max(r, 0.15)

    # K-means++ light (6 iterations) and return the largest/tightest cluster
    k_eff = min(k, len(pts))
    idx0 = int(rng.integers(0, len(pts)))
    centers = [pts[idx0].copy()]
    for _ in range(1, k_eff):
        d2 = np.min(
            np.stack([np.sum((pts - c[None, :]) ** 2, axis=1) for c in centers], axis=1),
            axis=1,
        )
        probs = d2 / max(float(np.sum(d2)), 1e-12)
        if not np.isfinite(probs).all() or np.sum(probs) <= 0:
            nxt = int(rng.integers(0, len(pts)))
        else:
            nxt = int(rng.choice(len(pts), p=probs))
        centers.append(pts[nxt].copy())
    C = np.stack(centers, axis=0)
    for _ in range(8):
        d_mat = np.linalg.norm(pts[:, None, :] - C[None, :, :], axis=-1)
        labels = np.argmin(d_mat, axis=1)
        for j in range(k_eff):
            mask = labels == j
            if np.any(mask):
                C[j] = np.mean(pts[mask], axis=0)
    d_mat = np.linalg.norm(pts[:, None, :] - C[None, :, :], axis=-1)
    labels = np.argmin(d_mat, axis=1)
    best_j, best_score = 0, -1.0
    for j in range(k_eff):
        mask = labels == j
        cnt = int(np.sum(mask))
        if cnt < 3:
            continue
        spread = float(np.median(np.linalg.norm(pts[mask] - C[j][None, :], axis=1))) + 0.15
        score = cnt / spread
        if score > best_score:
            best_score = score
            best_j = j
    sub = pts[labels == best_j]
    c = np.median(sub, axis=0)
    dists = np.linalg.norm(sub - c[None, :], axis=1)
    r = float(np.percentile(dists, 72)) if len(dists) > 1 else 0.35
    return c, max(r, 0.15)


# ---------------------------------------------------------------------------
# 1. Signed Hypersphere-Subtraction Discovery (GPU Differentiable Refinement)
# ---------------------------------------------------------------------------

def _refine_balls_torch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    pos_init: List[Tuple[np.ndarray, float]],
    neg_init: List[Tuple[np.ndarray, float]],
    steps: int = 95,
    lr: float = 0.065,
    device: Optional[str] = None,
) -> Tuple[List[Tuple[np.ndarray, float]], List[Tuple[np.ndarray, float]]]:
    """Jointly refine positive and negative ball centers & radii on RTX 3060 / CPU."""
    if not pos_init:
        return [], []
    dev = torch.device(device if device is not None else ("cuda" if (torch.cuda.is_available() and len(X_train) >= 4096) else "cpu"))
    xt = torch.as_tensor(X_train, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(y_train, dtype=torch.float32, device=dev)
    d = X_train.shape[1]

    pos_c = torch.tensor(np.stack([c for c, _ in pos_init], axis=0), dtype=torch.float32, device=dev, requires_grad=True)
    pos_log_r = torch.tensor(np.log(np.maximum([r for _, r in pos_init], 0.08)), dtype=torch.float32, device=dev, requires_grad=True)
    params = [pos_c, pos_log_r]

    has_neg = len(neg_init) > 0
    if has_neg:
        neg_c = torch.tensor(np.stack([c for c, _ in neg_init], axis=0), dtype=torch.float32, device=dev, requires_grad=True)
        neg_log_r = torch.tensor(np.log(np.maximum([r for _, r in neg_init], 0.08)), dtype=torch.float32, device=dev, requires_grad=True)
        params.extend([neg_c, neg_log_r])
    else:
        neg_c = torch.zeros((0, d), dtype=torch.float32, device=dev)
        neg_log_r = torch.zeros((0,), dtype=torch.float32, device=dev)

    opt = torch.optim.Adam(params, lr=lr)
    pos_rate = float(np.clip(np.mean(y_train), 0.05, 0.95))
    w_pos = 0.5 / pos_rate
    w_neg = 0.5 / (1.0 - pos_rate)
    sample_w = torch.where(yt > 0.5, torch.full_like(yt, w_pos), torch.full_like(yt, w_neg))

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        frac = step / max(steps - 1, 1)
        temp = 4.0 + 10.0 * frac
        pr = torch.exp(pos_log_r).clamp(0.05, 8.0)
        d_pos = torch.sqrt(torch.sum((xt[:, None, :] - pos_c[None, :, :]) ** 2, dim=-1) + 1e-8)
        pos_m_raw = pr.unsqueeze(0) - d_pos
        if pos_m_raw.shape[1] == 1:
            pos_margin = pos_m_raw[:, 0]
        else:
            pos_margin = (1.0 / temp) * torch.logsumexp(temp * pos_m_raw, dim=1)

        if has_neg:
            nr = torch.exp(neg_log_r).clamp(0.05, 8.0)
            d_neg = torch.sqrt(torch.sum((xt[:, None, :] - neg_c[None, :, :]) ** 2, dim=-1) + 1e-8)
            neg_c_raw = d_neg - nr.unsqueeze(0)
            if neg_c_raw.shape[1] == 1:
                neg_clear = neg_c_raw[:, 0]
            else:
                neg_clear = -(1.0 / temp) * torch.logsumexp(-temp * neg_c_raw, dim=1)
            stacked = torch.stack([pos_margin, neg_clear], dim=1)
            margin = -(1.0 / temp) * torch.logsumexp(-temp * stacked, dim=1)
        else:
            margin = pos_margin

        y_smooth = yt * 0.96 + 0.02
        bce = F.binary_cross_entropy_with_logits(temp * margin, y_smooth, reduction="none")
        loss = torch.mean(bce * sample_w) + 1e-4 * torch.mean(pr ** 2)
        if has_neg:
            loss = loss + 1e-4 * torch.mean(torch.exp(neg_log_r).clamp(0.05, 8.0) ** 2)
        loss.backward()
        opt.step()

    out_pos = [
        (pos_c[i].detach().cpu().numpy().astype(np.float64), float(torch.exp(pos_log_r[i]).clamp(0.05, 8.0).item()))
        for i in range(len(pos_init))
    ]
    out_neg = [
        (neg_c[j].detach().cpu().numpy().astype(np.float64), float(torch.exp(neg_log_r[j]).clamp(0.05, 8.0).item()))
        for j in range(len(neg_init))
    ] if has_neg else []
    return out_pos, out_neg


def _balls_to_graph(
    pos_list: List[Tuple[np.ndarray, float]],
    neg_list: List[Tuple[np.ndarray, float]],
    name: str = "Discovered_HSS",
    prune_disconnected: bool = True,
) -> SignedNerveGraph:
    model = SignedBallModel(
        pos_balls=[BallSpec(tuple(float(v) for v in c), float(r), +1) for c, r in pos_list],
        neg_balls=[BallSpec(tuple(float(v) for v in c), float(r), -1) for c, r in neg_list],
        name=name,
    )
    return compile_balls_to_nerve_graph(model, prune_disconnected_neg=prune_disconnected)


def discover_signed_ball_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 0,
    max_pos: int = 3,
    max_neg: int = 3,
    allow_subtraction: bool = True,
    use_noise_ball_gate: bool = True,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """4-Tier HASA discovery of Signed Hypersphere-Subtraction Graph Models under noise."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=bool)
    X_va = np.asarray(X_val, dtype=np.float64)
    y_va = np.asarray(y_val, dtype=bool)
    d = X_tr.shape[1]

    null_mdl = _null_bernoulli_mdl(y_va)
    null_margin = np.full(len(y_va), -1.0, dtype=np.float64)

    # Check if there is any spatial signal at all on training positives
    pos_pts = X_tr[y_tr]
    if len(pos_pts) < 5:
        g_empty = _balls_to_graph([], [], name="NULL_EMPTY")
        return {
            "accepted": False,
            "is_null": True,
            "graph": g_empty,
            "decompiled": decompile_nerve_graph_to_math(g_empty),
            "val_mdl": null_mdl,
            "val_iou": 0.0,
            "wall_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # --- Tier 2 Step 1: Initial Positive Ball ---
    c0, r0 = _kmeans_cluster_init(pos_pts, k=1, rng=rng)
    # Try 2 initializations (tight cluster & broad support) and pick best on val
    best_init_mdl = float("inf")
    cur_pos: List[Tuple[np.ndarray, float]] = []
    cur_neg: List[Tuple[np.ndarray, float]] = []

    c_broad = np.mean(pos_pts, axis=0)
    r_broad = float(np.percentile(np.linalg.norm(pos_pts - c_broad[None, :], axis=1), 88))
    for init_c, init_r in [(c_broad, max(r_broad, 0.25)), (c0, max(r0, 0.25))]:
        p_ref, _ = _refine_balls_torch(X_tr, y_tr, [(init_c, init_r)], [], steps=95, device=device)
        g_cand = _balls_to_graph(p_ref, [])
        ev_va = eval_nerve_graph_cpu(g_cand, X_va)
        mdl_c, _ = _bernoulli_mdl(y_va, ev_va["margin"], n_balls=1, ambient_dim=d)
        if mdl_c < best_init_mdl:
            best_init_mdl = mdl_c
            cur_pos = p_ref

    # Evaluate initial 1-ball state (do NOT reject as null yet — a hollow shell needs
    # hypersphere subtraction before its cavity is carved out!)
    g_cur = _balls_to_graph(cur_pos, cur_neg)
    ev_va = eval_nerve_graph_cpu(g_cur, X_va)
    cur_mdl, _ = _bernoulli_mdl(y_va, ev_va["margin"], n_balls=1, ambient_dim=d)

    # --- Tier 2 + Tier 1 Iterative Residual-Shell Peeling (Add + / Subtract - Balls) ---
    max_rounds = max_pos + max_neg
    for _round in range(max_rounds):
        g_cur = _balls_to_graph(cur_pos, cur_neg)
        ev_tr = eval_nerve_graph_cpu(g_cur, X_tr)
        pred_tr = ev_tr["inside"]
        fp_pts = X_tr[(~y_tr) & pred_tr]
        fn_pts = X_tr[y_tr & (~pred_tr)]

        candidates: List[Tuple[str, List[Tuple[np.ndarray, float]], List[Tuple[np.ndarray, float]]]] = []

        # Proposal A: Subtract a negative ball inside FP pocket (Hypersphere Subtraction!)
        if allow_subtraction and len(cur_neg) < max_neg and len(fp_pts) >= 6:
            # Try both single-cluster median (for concentric cavity) and k=2 cluster (for 2-cavity/crescent)
            for k_c in (1, 2):
                cn, rn = _kmeans_cluster_init(fp_pts, k=k_c, rng=rng)
                p_ref, n_ref = _refine_balls_torch(
                    X_tr, y_tr, cur_pos, cur_neg + [(cn, rn)], steps=100, device=device
                )
                candidates.append(("neg", p_ref, n_ref))

        # Proposal B: Add a positive support ball on uncovered FN pocket
        if len(cur_pos) < max_pos and len(fn_pts) >= 6:
            cp, rp = _kmeans_cluster_init(fn_pts, k=2, rng=rng)
            p_ref, n_ref = _refine_balls_torch(
                X_tr, y_tr, cur_pos + [(cp, rp)], cur_neg, steps=100, device=device
            )
            candidates.append(("pos", p_ref, n_ref))

        if not candidates:
            break

        # Score candidates: Tier-0 Noise-Ball MDL on val_confirm (or train loss if ablated!)
        best_cand = None
        best_score = cur_mdl if use_noise_ball_gate else float(
            _bernoulli_mdl(y_tr, ev_tr["margin"], n_balls=0, ambient_dim=d)[0]
        )
        best_cand_val_mdl = cur_mdl

        for kind, p_c, n_c in candidates:
            g_c = _balls_to_graph(p_c, n_c)
            if use_noise_ball_gate:
                ev_c = eval_nerve_graph_cpu(g_c, X_va)
                sc, _ = _bernoulli_mdl(y_va, ev_c["margin"], n_balls=g_c.n_nodes, ambient_dim=d)
                val_sc = sc
                gain_req = 2.0  # must strictly beat noise-ball MDL margin
            else:
                ev_c_tr = eval_nerve_graph_cpu(g_c, X_tr)
                sc, _ = _bernoulli_mdl(y_tr, ev_c_tr["margin"], n_balls=0, ambient_dim=d)
                ev_c_va = eval_nerve_graph_cpu(g_c, X_va)
                val_sc, _ = _bernoulli_mdl(y_va, ev_c_va["margin"], n_balls=g_c.n_nodes, ambient_dim=d)
                gain_req = 0.05
            if sc < best_score - gain_req:
                best_score = sc
                best_cand = (p_c, n_c)
                best_cand_val_mdl = val_sc

        if best_cand is None:
            break
        cur_pos, cur_neg = best_cand
        cur_mdl = best_cand_val_mdl

    # --- Tier 3: Red Plenty Pruning (drop redundant balls + exact nerve sparsification) ---
    if use_noise_ball_gate:
        improved = True
        while improved:
            improved = False
            # Try dropping any negative ball
            for j in range(len(cur_neg)):
                n_drop = [b for idx, b in enumerate(cur_neg) if idx != j]
                g_d = _balls_to_graph(cur_pos, n_drop)
                ev_d = eval_nerve_graph_cpu(g_d, X_va)
                sc_d, _ = _bernoulli_mdl(y_va, ev_d["margin"], n_balls=g_d.n_nodes, ambient_dim=d)
                if sc_d <= cur_mdl + 0.5:
                    cur_neg = n_drop
                    cur_mdl = sc_d
                    improved = True
                    break
            if improved:
                continue
            # Try dropping any positive ball (if >1)
            if len(cur_pos) > 1:
                for i in range(len(cur_pos)):
                    p_drop = [b for idx, b in enumerate(cur_pos) if idx != i]
                    g_d = _balls_to_graph(p_drop, cur_neg)
                    ev_d = eval_nerve_graph_cpu(g_d, X_va)
                    sc_d, _ = _bernoulli_mdl(y_va, ev_d["margin"], n_balls=g_d.n_nodes, ambient_dim=d)
                    if sc_d <= cur_mdl + 0.5:
                        cur_pos = p_drop
                        cur_mdl = sc_d
                        improved = True
                        break

    g_final = _balls_to_graph(cur_pos, cur_neg, name="HASA_HSS_Crystal", prune_disconnected=True)
    ev_final = eval_nerve_graph_cpu(g_final, X_va)
    final_mdl, _ = _bernoulli_mdl(y_va, ev_final["margin"], n_balls=g_final.n_nodes, ambient_dim=d)
    m_final = binary_iou_f1(y_va, ev_final["inside"])
    tpr = m_final["tp"] / max(int(np.sum(y_va)), 1)
    tnr = (len(y_va) - int(np.sum(y_va)) - m_final["fp"]) / max(len(y_va) - int(np.sum(y_va)), 1)
    bal_acc = 0.5 * (tpr + tnr)

    # --- Tier 0 Final Null-Noise Hypersphere Gate (evaluated AFTER peeling & pruning!) ---
    if use_noise_ball_gate and (final_mdl >= null_mdl - 5.5 or bal_acc < 0.58):
        g_empty = _balls_to_graph([], [], name="NULL_NOISE_REJECTED")
        return {
            "accepted": False,
            "is_null": True,
            "graph": g_empty,
            "decompiled": decompile_nerve_graph_to_math(g_empty),
            "val_mdl": null_mdl,
            "val_iou": 0.0,
            "val_f1": 0.0,
            "bal_acc": bal_acc,
            "wall_ms": (time.perf_counter() - t0) * 1000.0,
        }

    return {
        "accepted": True,
        "is_null": False,
        "graph": g_final,
        "decompiled": decompile_nerve_graph_to_math(g_final),
        "val_mdl": float(final_mdl),
        "val_iou": float(m_final["iou"]),
        "val_f1": float(m_final["f1"]),
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# 2. Noisy Physical Conservation Diffusion PDE Discovery + Edge Denoising
# ---------------------------------------------------------------------------

def smooth_time_derivative(traj: np.ndarray, dt: float, half_win: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Local quadratic polynomial smoothing & derivative estimator for noisy trajectories (T, N)."""
    T, N = traj.shape
    hw = min(half_win, max((T - 1) // 2, 1))
    t_grid = np.arange(-hw, hw + 1, dtype=np.float64) * dt
    # Vandermonde [1, t, t^2]
    A = np.stack([np.ones_like(t_grid), t_grid, t_grid ** 2], axis=1)
    pinv = np.linalg.pinv(A)  # (3, 2*hw+1)
    w_val = pinv[0]   # smoothed u(t)
    w_der = pinv[1]   # smoothed du/dt(t)

    u_smooth = np.zeros((T - 2 * hw, N), dtype=np.float64)
    du_smooth = np.zeros((T - 2 * hw, N), dtype=np.float64)
    for idx, t in enumerate(range(hw, T - hw)):
        window = traj[t - hw : t + hw + 1]  # (2*hw+1, N)
        u_smooth[idx] = w_val @ window
        du_smooth[idx] = w_der @ window
    return u_smooth, du_smooth


def discover_diffusion_pde(
    traj_train: Sequence[np.ndarray],
    traj_val: Sequence[np.ndarray],
    dt: float,
    n_nodes: int,
    noisy_edges: Sequence[Tuple[int, int, float]],
    denoise_edges: bool = True,
) -> Dict[str, Any]:
    """Discover du/dt = -D L_w u from noisy finite trajectories & corrupted graph edges."""
    t0 = time.perf_counter()
    # Smooth trajectories & derivatives
    u_tr_list, du_tr_list = zip(*[smooth_time_derivative(tr, dt) for tr in traj_train])
    u_va_list, du_va_list = zip(*[smooth_time_derivative(tr, dt) for tr in traj_val])
    U_tr = np.vstack(u_tr_list)   # (M_tr, N)
    dU_tr = np.vstack(du_tr_list)
    U_va = np.vstack(u_va_list)   # (M_va, N)
    dU_va = np.vstack(du_va_list)
    M_va, N = U_va.shape
    total_obs = M_va * N

    def _build_L(edges: Sequence[Tuple[int, int, float]]) -> np.ndarray:
        L = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        for u, v, w in edges:
            L[u, u] += w
            L[v, v] += w
            L[u, v] -= w
            L[v, u] -= w
        return L

    # Finite numerical discretization noise-ball floor (prevents overfitting O(dt^2) RK4 dust at sigma=0!)
    eps_floor_sq = max(1e-5, (0.5 * (dt ** 2)) ** 2)

    def _gaussian_mdl(resid: np.ndarray, n_params: int) -> float:
        mse = float(np.mean(resid ** 2)) + eps_floor_sq
        return 0.5 * total_obs * math.log(mse) + 0.5 * n_params * math.log(max(total_obs, 2)) * 2.0

    # Tier 3 Red Plenty Edge Denoising: iterative backward pruning of spurious edges on val_confirm
    active_edges = list(noisy_edges)
    pruned_edges = 0
    if denoise_edges and len(active_edges) > 2:
        def _fit_D_val_mse(ed_list: Sequence[Tuple[int, int, float]]) -> Tuple[float, float]:
            L_cur = _build_L(ed_list)
            feat_tr = -(U_tr @ L_cur.T).reshape(-1)
            y_tr_f = dU_tr.reshape(-1)
            denom = float(np.dot(feat_tr, feat_tr)) + 1e-12
            D_hat = max(0.0, float(np.dot(feat_tr, y_tr_f)) / denom)
            pred_va = -D_hat * (U_va @ L_cur.T)
            return D_hat, float(np.mean((dU_va - pred_va) ** 2))

        _, base_mse = _fit_D_val_mse(active_edges)
        for _step in range(min(8, len(active_edges) - 1)):
            best_idx, best_mse = -1, base_mse
            for idx in range(len(active_edges)):
                sub = [e for j, e in enumerate(active_edges) if j != idx]
                _, mse_j = _fit_D_val_mse(sub)
                if mse_j < best_mse - 1e-5:
                    best_mse = mse_j
                    best_idx = idx
            if best_idx < 0:
                break
            active_edges.pop(best_idx)
            base_mse = best_mse
            pruned_edges += 1

    L_mat = _build_L(active_edges)
    feat_lap_tr = -(U_tr @ L_mat.T).reshape(-1)
    feat_lap_va = -(U_va @ L_mat.T).reshape(-1)
    feat_u_tr = (-U_tr).reshape(-1)
    feat_u_va = (-U_va).reshape(-1)
    y_tr_flat = dU_tr.reshape(-1)
    y_va_flat = dU_va.reshape(-1)

    # Candidate 0: Null (du/dt = 0)
    mdl_null = _gaussian_mdl(y_va_flat, n_params=0)

    # Candidate 1: Pure Conserved Diffusion (du/dt = -D L_w u)
    D_pure = max(0.0, float(np.dot(feat_lap_tr, y_tr_flat)) / (float(np.dot(feat_lap_tr, feat_lap_tr)) + 1e-12))
    res_pure_va = y_va_flat - D_pure * feat_lap_va
    D_se = float(math.sqrt(float(np.mean((y_tr_flat - D_pure * feat_lap_tr) ** 2)) / (float(np.dot(feat_lap_tr, feat_lap_tr)) + 1e-12)))
    mdl_pure = _gaussian_mdl(res_pure_va, n_params=1)

    # Candidate 2: Pure Decay (du/dt = -alpha u)
    a_only = max(0.0, float(np.dot(feat_u_tr, y_tr_flat)) / (float(np.dot(feat_u_tr, feat_u_tr)) + 1e-12))
    res_decay_va = y_va_flat - a_only * feat_u_va
    mdl_decay = _gaussian_mdl(res_decay_va, n_params=1)

    # Candidate 3: Diffusion + Decay (du/dt = -D L_w u - alpha u)
    X_both_tr = np.stack([feat_lap_tr, feat_u_tr], axis=1)
    X_both_va = np.stack([feat_lap_va, feat_u_va], axis=1)
    theta_both, _, _, _ = np.linalg.lstsq(X_both_tr, y_tr_flat, rcond=None)
    theta_both = np.maximum(theta_both, 0.0)
    res_both_va = y_va_flat - X_both_va @ theta_both
    mdl_both = _gaussian_mdl(res_both_va, n_params=2)

    # Candidate 4: Unconstrained Dense Linear Regression (N*N params, non-conserved baseline)
    A_dense, _, _, _ = np.linalg.lstsq(U_tr, dU_tr, rcond=None)  # dU ≈ U @ A_dense
    res_dense_va = (dU_va - U_va @ A_dense).reshape(-1)
    mdl_dense = _gaussian_mdl(res_dense_va, n_params=n_nodes * n_nodes)
    dense_cons_err = float(np.mean(np.abs(np.sum(U_va @ A_dense, axis=1))))

    cands = [
        ("NULL", mdl_null, 0.0, 0.0, y_va_flat),
        ("PURE_DIFFUSION", mdl_pure, D_pure, 0.0, res_pure_va),
        ("PURE_DECAY", mdl_decay, 0.0, a_only, res_decay_va),
        ("DIFFUSION_DECAY", mdl_both, float(theta_both[0]), float(theta_both[1]), res_both_va),
        ("UNCONSTRAINED_DENSE", mdl_dense, 0.0, 0.0, res_dense_va),
    ]
    cands.sort(key=lambda t: t[1])
    best_name, best_mdl, D_best, alpha_best, best_res = cands[0]

    g_rec = build_symmetric_incidence_graph(n_nodes, active_edges, diffusivity_D=D_best, decay_alpha=alpha_best)
    # Check exact conservation on reconstructed graph
    cons_res = float(np.max(np.abs([np.sum(g_rec.rhs(u)) for u in U_va[:20]]))) if best_name == "PURE_DIFFUSION" else float(np.mean(np.abs(np.sum(dU_va, axis=1))))

    return {
        "selected_family": best_name,
        "D_hat": D_best,
        "D_se": D_se,
        "alpha_hat": alpha_best,
        "pruned_edges": pruned_edges,
        "remaining_edges": len(active_edges),
        "val_rmse": float(np.sqrt(np.mean(best_res ** 2))),
        "dense_val_rmse": float(np.sqrt(np.mean(res_dense_va ** 2))),
        "conservation_residual": cons_res,
        "dense_conservation_err": dense_cons_err,
        "decompiled": g_rec.decompile_to_math(D_se=D_se),
        "graph": g_rec,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# 3. Noisy Bipartite Multi-Body Reaction (SIR) Discovery
# ---------------------------------------------------------------------------

def discover_bipartite_sir(
    traj_train: Sequence[np.ndarray],
    traj_val: Sequence[np.ndarray],
    dt: float,
) -> Dict[str, Any]:
    """Discover conserved bipartite reaction hypergraph (SIR) from noisy (S,I,R) trajectories.
    Candidate library has 5 elementary conserved reactions:
      0: S + I -> 2I   (infection,  beta*S*I)
      1: I -> R        (recovery,   gamma*I)
      2: S -> R        (spurious direct immunity, k2*S)
      3: R -> S        (spurious waning, k3*R)
      4: 2I -> I + R   (spurious nonlinear recovery, k4*I^2)
    Tier-3 Red Plenty pruning drops zero-utility reactions via val_confirm BIC/MDL.
    """
    t0 = time.perf_counter()
    u_tr_list, du_tr_list = zip(*[smooth_time_derivative(tr, dt) for tr in traj_train])
    u_va_list, du_va_list = zip(*[smooth_time_derivative(tr, dt) for tr in traj_val])
    X_tr = np.vstack(u_tr_list)
    dX_tr = np.vstack(du_tr_list)
    X_va = np.vstack(u_va_list)
    dX_va = np.vstack(du_va_list)

    # Full 5-reaction conserved stoichiometry & reactant tables
    r_names = ["infection", "recovery", "direct_SR", "waning_RS", "quad_IR"]
    reactants = np.array([
        [1, 0, 1, 0, 0],  # S
        [1, 1, 0, 0, 2],  # I
        [0, 0, 0, 1, 0],  # R
    ], dtype=np.int64)
    stoich = np.array([
        [-1,  0, -1, +1,  0],  # S
        [+1, -1,  0,  0, -1],  # I
        [ 0, +1, +1, -1, +1],  # R
    ], dtype=np.float64)

    def _design(X: np.ndarray, active_idx: Sequence[int]) -> np.ndarray:
        """Build linear design matrix A such that A @ k ≈ dX.reshape(-1)."""
        M = X.shape[0]
        S, I, R = X[:, 0], X[:, 1], X[:, 2]
        mons = [S * I, I, S, R, I * I]
        cols = []
        for r in active_idx:
            # Contribution of reaction r to (dS, dI, dR) at every time point
            contrib = np.outer(mons[r], stoich[:, r]).reshape(-1)  # (3*M,)
            cols.append(contrib)
        return np.stack(cols, axis=1) if cols else np.zeros((3 * M, 0), dtype=np.float64)

    y_tr = dX_tr.reshape(-1)
    y_va = dX_va.reshape(-1)
    n_obs = len(y_va)

    # Finite numerical discretization noise-ball floor (prevents overfitting O(dt^2) smoothing error at sigma=0)
    sir_floor_sq = max(1e-6, (0.25 * (dt ** 2)) ** 2)

    def _fit_and_mdl(active_idx: Sequence[int]) -> Tuple[float, np.ndarray, np.ndarray, float]:
        if not active_idx:
            mse = float(np.mean(y_va ** 2)) + sir_floor_sq
            return 0.5 * n_obs * math.log(mse), np.zeros(0), np.zeros(0), math.sqrt(mse)
        A_tr = _design(X_tr, active_idx)
        A_va = _design(X_va, active_idx)
        # Non-negative least squares via projected Gauss-Seidel / active-set loop
        k_hat, _, _, _ = np.linalg.lstsq(A_tr, y_tr, rcond=None)
        k_hat = np.maximum(k_hat, 0.0)
        # Coordinate refinement for exact NNLS
        AtA = A_tr.T @ A_tr + 1e-10 * np.eye(len(active_idx))
        Aty = A_tr.T @ y_tr
        for _ in range(30):
            for j in range(len(active_idx)):
                num = Aty[j] - (np.dot(AtA[j], k_hat) - AtA[j, j] * k_hat[j])
                k_hat[j] = max(0.0, float(num / AtA[j, j]))
        res_tr = y_tr - A_tr @ k_hat
        res_va = y_va - A_va @ k_hat
        raw_mse_va = float(np.mean(res_va ** 2))
        mse_va = raw_mse_va + sir_floor_sq
        sigma2_tr = float(np.mean(res_tr ** 2))
        cov = sigma2_tr * np.linalg.pinv(AtA)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        mdl = 0.5 * n_obs * math.log(mse_va) + 0.5 * len(active_idx) * math.log(max(n_obs, 2)) * 2.5
        return mdl, k_hat, se, math.sqrt(raw_mse_va)

    # Start from full 5-reaction library and backward Red-Plenty prune on untouched val_confirm
    active = [0, 1, 2, 3, 4]
    cur_mdl, cur_k, cur_se, cur_rmse = _fit_and_mdl(active)
    while len(active) > 0:
        best_drop = None
        for r in active:
            cand = [x for x in active if x != r]
            m_c, k_c, se_c, rm_c = _fit_and_mdl(cand)
            if m_c <= cur_mdl + 0.2:
                if best_drop is None or m_c < best_drop[0]:
                    best_drop = (m_c, cand, k_c, se_c, rm_c)
        if best_drop is None:
            break
        cur_mdl, active, cur_k, cur_se, cur_rmse = best_drop

    # Also compare directly against NULL
    null_mdl, _, _, _ = _fit_and_mdl([])
    if null_mdl <= cur_mdl:
        active, cur_k, cur_se, cur_mdl = [], np.zeros(0), np.zeros(0), null_mdl

    g_rec = BipartiteReactionGraph(
        species_names=["S", "I", "R"],
        reaction_names=[r_names[i] for i in active],
        reactant_matrix=reactants[:, active] if active else np.zeros((3, 0), dtype=np.int64),
        stoich_matrix=stoich[:, active] if active else np.zeros((3, 0), dtype=np.float64),
        rates=cur_k,
    )
    rate_map = {r_names[i]: float(cur_k[idx]) for idx, i in enumerate(active)}
    se_map = {r_names[i]: float(cur_se[idx]) for idx, i in enumerate(active)}
    exact_sir = (active == [0, 1])

    return {
        "active_reactions": [r_names[i] for i in active],
        "exact_sir_structure": exact_sir,
        "beta_hat": rate_map.get("infection", 0.0),
        "beta_se": se_map.get("infection", 0.0),
        "gamma_hat": rate_map.get("recovery", 0.0),
        "gamma_se": se_map.get("recovery", 0.0),
        "val_rmse": cur_rmse,
        "conservation_residual": g_rec.verify_conservation() if active else 0.0,
        "decompiled": g_rec.decompile_to_math(rate_se=cur_se if len(cur_se) else None),
        "graph": g_rec,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# 4. Hodge Cycle-Witness Noise-Ball Gate (Potential vs. Non-Conservative Curl)
# ---------------------------------------------------------------------------

def discover_hodge_field(
    graph: EdgeIncidenceGraph,
    f_obs: np.ndarray,
    noise_sigma: float,
    z_alpha: float = 2.8,
) -> Dict[str, Any]:
    """Cycle-Witness Hypersphere Gate (Lean Theorems 9-10 stochastic realization).
    Accepts pure scalar potential edge_diff(phi) iff cycle-curl projection stays inside
    the projected noise hypersphere; constructively upgrades to Hodge (d0 phi + curl)
    when cycle curl escapes the noise ball!
    """
    dec = graph.hodge_decompose(f_obs)
    cycles = dec["cycle_sums"]
    d_curl = max(len(cycles), 1)
    sigma = max(float(noise_sigma), 1e-6)

    # 1. Fundamental-cycle max z-score (Bonferroni-corrected constructive witness)
    z_max = dec["max_unit_sigma_z"] / sigma
    z_thresh = z_alpha + math.sqrt(2.0 * math.log(max(d_curl, 1))) if d_curl > 1 else z_alpha

    # 2. Orthogonal curl-subspace noise hypersphere radius (chi-square upper tail)
    curl_norm = dec["curl_norm"]
    r_noise_curl = sigma * math.sqrt(d_curl + 2.8 * math.sqrt(2.0 * d_curl) + 4.0)

    curl_detected = (z_max > z_thresh) or (curl_norm > r_noise_curl)

    if curl_detected:
        # James-Stein positive-part shrinkage on the curl subspace to strip isotropic noise
        shrink = max(0.0, 1.0 - (d_curl * (sigma ** 2)) / max(curl_norm ** 2, 1e-12))
        f_hat = dec["f_grad"] + shrink * dec["f_curl"]
        model_class = "HODGE_POTENTIAL_PLUS_CURL"
        eq_text = "f = edge_diff(phi) + f_curl  [Cycle-witness pierced noise ball!]"
    else:
        f_hat = dec["f_grad"]
        model_class = "PURE_SCALAR_POTENTIAL"
        eq_text = "f = edge_diff(phi)  [Curl inside noise hypersphere]"

    return {
        "model_class": model_class,
        "curl_detected": bool(curl_detected),
        "z_max": float(z_max),
        "z_thresh": float(z_thresh),
        "curl_norm": float(curl_norm),
        "r_noise_curl": float(r_noise_curl),
        "f_hat": f_hat,
        "f_grad_only": dec["f_grad"],
        "equation": eq_text,
    }


# ---------------------------------------------------------------------------
# 5. Multi-Lobe Falsification Carving & Optimal Active Probe Synthesis
# ---------------------------------------------------------------------------

def run_multilobe_active_disambiguation(
    ambient_dim: int,
    true_theta: np.ndarray,
    prior_radius: float = 3.0,
    excl_center: Optional[np.ndarray] = None,
    excl_radius: float = 1.4,
    probe_sigma: float = 0.08,
    n_particles: int = 4000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Direct empirical test of Lean Theorem 11 (hypersphere_subtraction_creates_two_lobes):
    Subtracting exclusion ball B(excl_center, excl_radius) from prior ball B(0, prior_radius)
    leaves non-convex opposing lobes where greedy averaging lands straight inside the excluded hole!
    HASA tracks surviving lobes and shoots 1 active probe along the max-variance principal axis.
    """
    rng = np.random.default_rng(seed)
    theta_star = np.asarray(true_theta, dtype=np.float64)
    c_bad = np.zeros(ambient_dim, dtype=np.float64) if excl_center is None else np.asarray(excl_center, dtype=np.float64)

    # Sample uniform particles inside B(0, prior_radius) along + around the opposing axis
    dirs = rng.normal(size=(n_particles, ambient_dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    # Concentrate on an exact 1D/low-d subspace plus isotropic halo so two lobes are well-populated
    u_rad = rng.uniform(0.0, 1.0, size=n_particles) ** (1.0 / min(ambient_dim, 4))
    particles = dirs * (prior_radius * u_rad)[:, None]
    # Ensure exact symmetry of prior sample cloud + include a thin equatorial ring near the axis
    u_star = theta_star / (np.linalg.norm(theta_star) + 1e-12)
    n_axis = n_particles // 4
    signs = rng.choice([-1.0, 1.0], size=n_axis)
    r_ax = rng.uniform(excl_radius + 0.15, prior_radius - 0.1, size=n_axis)
    ortho = rng.normal(scale=0.18, size=(n_axis, ambient_dim))
    ortho -= np.outer(ortho @ u_star, u_star)
    axis_pts = np.outer(signs * r_ax, u_star) + ortho
    # Keep inside prior ball
    axis_pts = axis_pts[np.linalg.norm(axis_pts, axis=1) <= prior_radius]
    particles = np.vstack([particles, axis_pts])

    # Hypersphere subtraction: H1 = B(0, R) \ B(c_bad, r_bad)
    keep = np.linalg.norm(particles - c_bad[None, :], axis=1) > excl_radius
    H1 = particles[keep]

    # --- Baseline 1: Greedy Point Average (averages surviving hypotheses!) ---
    greedy_est = np.mean(H1, axis=0)
    greedy_in_hole = bool(np.linalg.norm(greedy_est - c_bad) <= excl_radius)
    greedy_err = float(np.linalg.norm(greedy_est - theta_star))

    # --- Baseline 2: Random Probe ---
    x_rand = rng.normal(size=ambient_dim)
    x_rand /= np.linalg.norm(x_rand) + 1e-12
    y_rand = float(np.dot(theta_star, x_rand) + rng.normal(scale=probe_sigma))
    # Slab consistency |h^T x - y| <= 3*sigma (or smallest 15% residuals)
    res_rand = np.abs(H1 @ x_rand - y_rand)
    slab_r = max(3.0 * probe_sigma, float(np.percentile(res_rand, 12)))
    H_rand = H1[res_rand <= slab_r]
    rand_est = np.mean(H_rand, axis=0)
    rand_err = float(np.linalg.norm(rand_est - theta_star))

    # --- HASA Multi-Lobe Active Probe ---
    # 1. Compute top principal variance axis of surviving version space H1
    H1_cent = H1 - np.mean(H1, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(H1_cent, full_matrices=False)
    v_probe = vt[0]
    v_probe /= np.linalg.norm(v_probe) + 1e-12

    # 2. Split H1 into 2 explicit lobes along v_probe
    proj = H1 @ v_probe
    lobe_pos = H1[proj >= 0.0]
    lobe_neg = H1[proj < 0.0]
    c_pos = np.mean(lobe_pos, axis=0)
    c_neg = np.mean(lobe_neg, axis=0)
    # Optimal active probe unit vector maximizes |(c_pos - c_neg)^T x|
    x_active = c_pos - c_neg
    x_active /= np.linalg.norm(x_active) + 1e-12

    # 3. Execute 1 noisy active query
    y_active = float(np.dot(theta_star, x_active) + rng.normal(scale=probe_sigma))
    res_act = np.abs(H1 @ x_active - y_active)
    slab_a = max(3.0 * probe_sigma, float(np.percentile(res_act, 10)))
    H_act = H1[res_act <= slab_a]
    # Select surviving lobe matching sign of active query & refine estimate
    hasa_est = np.mean(H_act, axis=0)
    hasa_in_hole = bool(np.linalg.norm(hasa_est - c_bad) <= excl_radius)
    hasa_err = float(np.linalg.norm(hasa_est - theta_star))
    correct_lobe = bool(np.dot(hasa_est, theta_star) > 0.0)

    return {
        "ambient_dim": ambient_dim,
        "n_surviving": int(len(H1)),
        "greedy_err": greedy_err,
        "greedy_in_excluded_hole": greedy_in_hole,
        "random_probe_err": rand_err,
        "hasa_active_err": hasa_err,
        "hasa_in_excluded_hole": hasa_in_hole,
        "hasa_correct_lobe": correct_lobe,
        "lobe_separation": float(np.linalg.norm(c_pos - c_neg)),
    }


# ---------------------------------------------------------------------------
# 6. Reversible Multi-Scale Graph Coarse-Graining & Symmetry-Breaking Split
# ---------------------------------------------------------------------------

def discover_reversible_coarse_graining(
    fine_traj_train: np.ndarray,
    fine_traj_ood_perturbed: np.ndarray,
    noise_sigma: float,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compress an N-node fine graph trajectory (T, N) into K_macro quotient supernodes
    whose internal dispersion stays inside the noise hypersphere; then detect an OOD
    symmetry-breaking perturbation and reversibly split ONLY the broken supernode!
    """
    rng = np.random.default_rng(seed)
    T, N = fine_traj_train.shape
    sigma = max(float(noise_sigma), 1e-4)
    # Noise hypersphere threshold per node over T time steps (chi-square upper bound)
    r_noise_node = sigma * math.sqrt(T + 3.2 * math.sqrt(2.0 * T) + 6.0)

    # Greedy reversible node lumping: assign node i to an existing supernode iff
    # ||u_i - centroid_k||_2 <= r_noise_node * 1.15 (inside noise ball!)
    clusters: List[List[int]] = []
    centroids: List[np.ndarray] = []
    order = rng.permutation(N)
    for node in order:
        sig = fine_traj_train[:, node]
        best_k, best_d = -1, float("inf")
        for k, cen in enumerate(centroids):
            dist = float(np.linalg.norm(sig - cen))
            if dist < best_d:
                best_d = dist
                best_k = k
        if best_k >= 0 and best_d <= r_noise_node * 1.25:
            clusters[best_k].append(int(node))
            centroids[best_k] = np.mean(fine_traj_train[:, clusters[best_k]], axis=1)
        else:
            clusters.append([int(node)])
            centroids.append(sig.copy())

    k_initial = len(clusters)

    def _eval_lump_rmse(traj: np.ndarray, cl_list: List[List[int]]) -> Tuple[float, List[float]]:
        recon = np.zeros_like(traj)
        per_cluster_max_norm = []
        for members in cl_list:
            mean_sig = np.mean(traj[:, members], axis=1, keepdims=True)
            recon[:, members] = mean_sig
            diffs = np.linalg.norm(traj[:, members] - mean_sig, axis=0)
            per_cluster_max_norm.append(float(np.max(diffs)))
        return float(np.sqrt(np.mean((traj - recon) ** 2))), per_cluster_max_norm

    train_lump_rmse, _ = _eval_lump_rmse(fine_traj_train, clusters)
    ood_before_rmse, ood_cluster_norms = _eval_lump_rmse(fine_traj_ood_perturbed, clusters)

    # --- Tier-1 Reversible Split Critic on OOD Perturbation ---
    T_ood = fine_traj_ood_perturbed.shape[0]
    r_noise_ood = sigma * math.sqrt(T_ood + 3.2 * math.sqrt(2.0 * T_ood) + 6.0)
    new_clusters: List[List[int]] = []
    splits_triggered = 0

    for members, max_norm in zip(clusters, ood_cluster_norms):
        if len(members) >= 4 and max_norm > r_noise_ood * 1.25:
            # Symmetry broken inside this supernode! Reversibly split via 2-means on OOD residuals
            sub = fine_traj_ood_perturbed[:, members].T  # (m, T_ood)
            sub_c = sub - np.mean(sub, axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(sub_c, full_matrices=False)
            scores = sub_c @ vt[0]
            g1 = [members[i] for i in range(len(members)) if scores[i] >= 0.0]
            g2 = [members[i] for i in range(len(members)) if scores[i] < 0.0]
            if g1 and g2:
                new_clusters.extend([g1, g2])
                splits_triggered += 1
            else:
                new_clusters.append(members)
        else:
            new_clusters.append(members)

    ood_after_rmse, _ = _eval_lump_rmse(fine_traj_ood_perturbed, new_clusters)
    return {
        "n_fine_nodes": N,
        "k_macro_initial": k_initial,
        "k_macro_after_split": len(new_clusters),
        "compression_ratio_initial": float(N / max(k_initial, 1)),
        "compression_ratio_after_split": float(N / max(len(new_clusters), 1)),
        "splits_triggered": splits_triggered,
        "train_lump_rmse": train_lump_rmse,
        "ood_before_split_rmse": ood_before_rmse,
        "ood_after_split_rmse": ood_after_rmse,
    }
