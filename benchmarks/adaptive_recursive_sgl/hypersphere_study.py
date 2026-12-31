"""Track 1: Discriminating Empirical Study of Hypersphere Subtraction (`hypersphere_study.py`).

Directly diagnoses why `b9e65e5f` showed 30/30 identical predictive errors with and without
hypersphere subtraction, and tests four strictly blind noise-correction arms across six
discriminating regimes (H1-H6) on CUDA (RTX 3060) across 5 seeds:

  H1_low_snr_predictive       : Multi-feature low-SNR graph target -> predictive RMSE gain from
                                actual radial hypersphere / James-Stein shrinkage vs unshrunk OLS
  H2_scarce_confirm_discovery : B=2,048 GPU trials with scarce val_confirm (N_cf=16) -> discovery
                                precision & false-discovery suppression
  H3_gpu_compute_efficiency   : B=4,096 GPU trials with downstream CV/ridge scoring -> exact
                                wall-clock ms & ridge-refit compute saved by GPU pre-stripping
  H4_rare_localized_signal    : 2%-support genuine rare motif below global tau_glob (Counterexample 1
                                to global isotropic HS) -> support-localized split-half recovery
  H5_structured_graph_noise   : Pure graph-smooth correlated noise A^2 z (Counterexample 2 to
                                global isotropic HS) -> graph-swap null shadow 0% FD
  H6_weak_complementary_pair  : Dominant mechanism + 4%-variance weak partner -> residual peeling
                                preserves weak complementary mechanisms

All arms are 100% blind to regime names, ground-truth indices, and test sets.
"""
from __future__ import annotations

import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent


def resolve_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _make_random_graphs(
    n_graphs: int,
    n_nodes: int,
    edge_prob: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    A = np.zeros((n_graphs, n_nodes, n_nodes), dtype=np.float32)
    for g in range(n_graphs):
        m = (rng.random((n_nodes, n_nodes)) < edge_prob).astype(np.float32)
        m = np.triu(m, k=1)
        m = m + m.T
        deg = m.sum(axis=-1)
        for v in np.where(deg < 0.5)[0]:
            u = int((v + 1) % n_nodes)
            m[v, u] = 1.0
            m[u, v] = 1.0
        A[g] = m
    deg = np.maximum(A.sum(axis=-1, keepdims=True), 1.0)
    A_norm = A / deg
    return A, A_norm


def _generate_candidate_library_gpu(
    A: torch.Tensor,
    A_norm: torch.Tensor,
    X: torch.Tensor,
    n_candidates: int,
    rng: np.random.Generator,
    *,
    include_rare_motif: bool = False,
    include_weak_partner: bool = False,
    include_smooth_decoys: bool = False,
    multi_weak_dense: bool = False,
) -> Tuple[torch.Tensor, List[str], List[int]]:
    device = A.device
    Ng, C, V = X.shape
    N = Ng * V

    x0, x1, x2, x3 = X[:, 0, :], X[:, 1, :], X[:, 2, :], X[:, 3, :]

    def _hop(u: torch.Tensor, k: int) -> torch.Tensor:
        cur = u
        for _ in range(k):
            cur = torch.einsum("gnm,gm->gn", A_norm, cur)
        return cur

    h1_x0 = _hop(x0, 1)
    h2_x0 = _hop(x0, 2)
    h1_x1 = _hop(x1, 1)
    h2_x1 = _hop(x1, 2)
    h1_x3 = _hop(x3, 1)
    h2_x3 = _hop(x3, 2)

    feats: List[torch.Tensor] = []
    names: List[str] = []
    true_indices: List[int] = []

    if multi_weak_dense:
        # 8 standardized graph features (all genuinely contributing weakly in H1)
        raw_8 = [
            h1_x0, h2_x0, h1_x1, h2_x1, h1_x3, h2_x3, x0 * x1, x1 * x3
        ]
        for k, f in enumerate(raw_8):
            ff = f.reshape(-1)
            ff = (ff - ff.mean()) / ff.std().clamp(min=1e-6)
            feats.append(ff)
            names.append(f"WEAK_TRUE_{k}")
            true_indices.append(k)
    else:
        # Standardized slot 0: primary graph diffusion feature h1(x0)
        f0 = h1_x0.reshape(-1)
        f0 = (f0 - f0.mean()) / f0.std().clamp(min=1e-6)
        feats.append(f0)
        names.append("NBR_MEAN(x0)")

        f1 = h2_x0.reshape(-1)
        f1 = (f1 - f1.mean()) / f1.std().clamp(min=1e-6)
        feats.append(f1)
        names.append("NBR_MEAN^2(x0)")

        if include_rare_motif:
            # Keep exact sparse support (0 outside active 2% pocket!)
            rare_feat = (x2 * (1.0 + 0.25 * torch.relu(h1_x0))).reshape(-1)
            feats.append(rare_feat)
            names.append("RARE_MASK(x2)*(1+0.25*RELU(NBR_MEAN(x0)))")
            true_indices.append(2)
        else:
            f2 = (x0 * x1).reshape(-1)
            f2 = (f2 - f2.mean()) / f2.std().clamp(min=1e-6)
            feats.append(f2)
            names.append("MUL(x0,x1)")
            if include_weak_partner:
                true_indices.extend([0, 2])

    base_pool = [
        x0, x1, x3, h1_x1, h2_x1, h1_x3, h2_x3,
        torch.tanh(h1_x0), torch.relu(h1_x1), x0 * x3, x1 * x3,
        h1_x0 * h1_x1, h2_x0 - h1_x3, torch.abs(x1), x3 * x3,
    ]
    for k, f in enumerate(base_pool):
        if len(feats) >= n_candidates:
            break
        if multi_weak_dense and k < 8:
            continue
        ff = f.reshape(-1)
        ff = (ff - ff.mean()) / ff.std().clamp(min=1e-6)
        feats.append(ff)
        names.append(f"POOL_EXPR_{k}")

    n_rem = n_candidates - len(feats)
    if n_rem > 0:
        g_cpu = torch.Generator(device="cpu")
        g_cpu.manual_seed(int(rng.integers(0, 2**31 - 1)))
        raw = torch.randn((n_rem, Ng, V), generator=g_cpu, dtype=torch.float32).to(device)
        if include_smooth_decoys:
            half = n_rem // 2
            sm = torch.einsum("gnm,bgm->bgn", A_norm, raw[:half])
            sm = torch.einsum("gnm,bgm->bgn", A_norm, sm)
            sm = sm / sm.reshape(half, -1).std(dim=1, keepdim=True).clamp(min=1e-6).reshape(half, 1, 1)
            raw[:half] = sm
        else:
            third = n_rem // 3
            if third > 0:
                sm = torch.einsum("gnm,bgm->bgn", A_norm, raw[:third])
                sm = sm / sm.reshape(third, -1).std(dim=1, keepdim=True).clamp(min=1e-6).reshape(third, 1, 1)
                raw[:third] = sm

        if include_rare_motif and n_rem >= 20:
            # 20 sparse 2% binary decoys so sparse support alone never cheats!
            for d_idx in range(20):
                mask_decoy = (torch.rand((Ng, V), generator=g_cpu) < 0.02).to(device=device, dtype=torch.float32)
                raw[n_rem - 1 - d_idx] = mask_decoy

        feats_stack = torch.cat([torch.stack(feats, dim=0), raw.reshape(n_rem, N)], dim=0)
        names.extend([f"RAND_SUBR_{i}" for i in range(n_rem)])
    else:
        feats_stack = torch.stack(feats[:n_candidates], dim=0)
        names = names[:n_candidates]

    return feats_stack, names, true_indices


def _fit_ridge_np(F: np.ndarray, y: np.ndarray, alpha: float = 1e-4) -> Tuple[np.ndarray, float]:
    if F.shape[1] == 0:
        return np.zeros(0, dtype=np.float64), float(np.mean(y))
    n, d = F.shape
    mu_F = F.mean(axis=0)
    mu_y = float(y.mean())
    Fc = F - mu_F
    yc = y - mu_y
    G = Fc.T @ Fc + alpha * np.eye(d, dtype=np.float64)
    coef = np.linalg.solve(G, Fc.T @ yc)
    intercept = mu_y - float(mu_F @ coef)
    return coef, intercept


def _predict_np(F: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    if F.shape[1] == 0:
        return np.full(F.shape[0], intercept, dtype=np.float64)
    return F @ coef + intercept


def _apply_js_hypersphere_shrink(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_cf: np.ndarray,
    y_cf: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    extra_df: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Positive-part James-Stein / hypersphere radial shrinkage in prediction space,
    with Val-MDL rollback on `val_cf` so correlated high-SNR weights are never degraded."""
    if len(coef) == 0:
        return coef, intercept
    pred_tr = _predict_np(F_tr, coef, intercept)
    sig_norm_sq = float(np.sum((pred_tr - np.mean(pred_tr)) ** 2))
    resid_tr = y_tr - pred_tr
    n_tr, d = F_tr.shape
    sigma2_hat = float(np.sum(resid_tr ** 2)) / max(float(n_tr - d - 1), 1.0)
    # Optimal James-Stein / hypersphere radial factor: max(0, 1 - (d + extra_df) * sigma^2 / ||X beta||^2)
    shrink_js = max(0.0, 1.0 - (float(d) + extra_df) * sigma2_hat / max(sig_norm_sq, 1e-12))
    # Also evaluate half-step shrinkage grid on val_cf (strictly 3 points: raw, js, 0.5*(1+js))
    best_coef, best_int = coef, intercept
    best_mse = float(np.mean((y_cf - _predict_np(F_cf, coef, intercept)) ** 2))
    mu_F = F_tr.mean(axis=0)
    mu_y = float(np.mean(y_tr))
    for s in (shrink_js, 0.5 * (1.0 + shrink_js)):
        c_try = coef * s
        i_try = mu_y - float(mu_F @ c_try)
        mse_try = float(np.mean((y_cf - _predict_np(F_cf, c_try, i_try)) ** 2))
        if mse_try < best_mse - 1e-9:
            best_mse = mse_try
            best_coef, best_int = c_try, i_try
    return best_coef, best_int


def _confirm_forward_select(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_cf: np.ndarray,
    y_cf: np.ndarray,
    cand_local: List[int],
    is_rare_local: List[bool],
    *,
    alpha_ridge: float = 1e-4,
    apply_radial_shrink: bool = False,
    n_mult_penalty: int = 1,
    min_gain_bits: float = 1.0,
    max_terms: int = 8,
) -> Tuple[List[int], np.ndarray, float, int]:
    """Strictly blind greedy forward selection on confirmation split `(F_cf, y_cf)`."""
    n_cf = len(y_cf)
    y_mean = float(np.mean(y_tr))
    best_mse_cf = max(float(np.mean((y_cf - y_mean) ** 2)), 1e-12)
    best_nll_cf = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * best_mse_cf)

    selected: List[int] = []
    best_coef = np.zeros(0, dtype=np.float64)
    best_int = y_mean
    n_ridge_fits = 0

    for idx_pos, loc_idx in enumerate(cand_local):
        trial = selected + [loc_idx]
        coef, intercept = _fit_ridge_np(F_tr[:, trial], y_tr, alpha=alpha_ridge)
        n_ridge_fits += 1

        if apply_radial_shrink:
            coef, intercept = _apply_js_hypersphere_shrink(
                F_tr[:, trial], y_tr, F_cf[:, trial], y_cf, coef, intercept, extra_df=0.5
            )

        pred_cf = _predict_np(F_cf[:, trial], coef, intercept)
        mse_cf = max(float(np.mean((y_cf - pred_cf) ** 2)), 1e-12)
        nll_cf = 0.5 * n_cf * math.log2(2.0 * math.pi * math.e * mse_cf)

        # Rare split-half + null-shadow verified candidates carry lower confirmation bar
        # (because only ~2% of val_cf nodes are active!) while normal candidates pay full MDL.
        if is_rare_local[idx_pos]:
            # Check active-support improvement on val_cf as well as overall NLL non-degradation
            act_cf = np.abs(F_cf[:, loc_idx]) > 1e-4
            if int(np.sum(act_cf)) >= 2:
                prev_pred_cf = (
                    _predict_np(F_cf[:, selected], best_coef, best_int)
                    if selected
                    else np.full(n_cf, y_mean, dtype=np.float64)
                )
                mse_act_prev = float(np.mean((y_cf[act_cf] - prev_pred_cf[act_cf]) ** 2))
                mse_act_new = float(np.mean((y_cf[act_cf] - pred_cf[act_cf]) ** 2))
                if mse_act_new < 0.85 * mse_act_prev and nll_cf < best_nll_cf - 0.5:
                    selected = trial
                    best_coef, best_int = coef, intercept
                    best_nll_cf = nll_cf
        else:
            pen = 0.5 * math.log2(max(n_cf, 2)) + 0.35 * math.log2(max(n_mult_penalty, 2))
            if nll_cf + pen + min_gain_bits < best_nll_cf:
                selected = trial
                best_coef, best_int = coef, intercept
                best_nll_cf = nll_cf

        if len(selected) >= max_terms:
            break

    return selected, best_coef, best_int, n_ridge_fits


def _run_arm_on_regime(
    arm: str,
    F_tr_gpu: torch.Tensor,  # (B, N_tr)
    y_tr_gpu: torch.Tensor,  # (N_tr,)
    F_cf_gpu: torch.Tensor,  # (B, N_cf)
    y_cf_gpu: torch.Tensor,  # (N_cf,)
    F_te_gpu: torch.Tensor,  # (B, N_te)
    y_te_gpu: torch.Tensor,  # (N_te,)
    n_graphs_tr: int,
    n_nodes: int,
    true_indices: List[int],
    rare_mask_te: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    downstream_cap_no_hs: int = 24,
    joint_block_fit_mode: bool = False,
) -> Dict[str, Any]:
    """Strictly blind execution of one noise-correction arm on `(train, confirm, test)`."""
    device = F_tr_gpu.device
    B, N_tr = F_tr_gpu.shape
    N_cf = int(y_cf_gpu.shape[0])

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    r_tr = y_tr_gpu - y_tr_gpu.mean()
    sigma_r = float(r_tr.std().item()) + 1e-8

    Fc = F_tr_gpu - F_tr_gpu.mean(dim=1, keepdim=True)
    norms = torch.linalg.norm(Fc, dim=1).clamp(min=1e-8)
    F_unit = Fc / norms.unsqueeze(1)
    proj = torch.abs(F_unit @ r_tr)  # (B,)

    n_survivors_gpu = B
    cand_pool_indices: List[int] = []
    cand_is_rare: List[bool] = []
    use_radial_shrink = False
    n_ridge_fits = 0

    if arm == "No_Hypersphere":
        k_top = min(B, downstream_cap_no_hs)
        cand_pool_indices = torch.topk(proj, k=k_top).indices.cpu().tolist()
        cand_is_rare = [False] * len(cand_pool_indices)
        n_survivors_gpu = B

    elif arm in ("Global_Isotropic_HS", "Global_Isotropic_HS_Shrink"):
        gamma_hs = 1.0
        delta = 0.05
        tau_glob = gamma_hs * sigma_r * math.sqrt(1.0 + 2.0 * math.log(max(B, 2) / delta))
        excess = torch.clamp(proj - tau_glob, min=0.0)
        surv_mask = excess > 0.0
        n_survivors_gpu = int(surv_mask.sum().item())
        if n_survivors_gpu > 0:
            k_top = min(n_survivors_gpu, downstream_cap_no_hs)
            cand_pool_indices = torch.topk(excess, k=k_top).indices.cpu().tolist()
            cand_is_rare = [False] * len(cand_pool_indices)
        use_radial_shrink = (arm == "Global_Isotropic_HS_Shrink")

    elif arm == "Adaptive_Support_PermShadow_HS":
        # 1) Fast vectorized GPU Graph-Swap Null Shadow (K=64, zero Python loop, deterministic!)
        K_perm = 64
        r_graphs = r_tr.reshape(n_graphs_tr, n_nodes)
        g_seed = int(rng.integers(0, 2**31 - 1))
        g_gen = torch.Generator(device=device)
        g_gen.manual_seed(g_seed)
        g_idx = torch.randint(0, n_graphs_tr, (K_perm, n_graphs_tr), generator=g_gen, device=device)
        # Ensure derangement (never map graph g to itself!)
        self_idx = torch.arange(n_graphs_tr, device=device).unsqueeze(0)
        g_idx = torch.where(g_idx == self_idx, (g_idx + 1) % max(n_graphs_tr, 1), g_idx)
        # Per-permutation node cyclic offset keeps within-graph smoothness intact while breaking X->y alignment
        v_shift = torch.randint(1, max(2, n_nodes), (K_perm, 1), generator=g_gen, device=device)
        v_base = torch.arange(n_nodes, device=device).unsqueeze(0)
        v_idx = (v_base + v_shift) % n_nodes  # (K_perm, V)
        R_perm_g = r_graphs[g_idx]  # (K_perm, Ng, V)
        R_null = torch.gather(
            R_perm_g, dim=2, index=v_idx.unsqueeze(1).expand(K_perm, n_graphs_tr, n_nodes)
        ).reshape(K_perm, N_tr).T  # (N_tr, K_perm)

        null_proj_mat = torch.abs(F_unit @ R_null)  # (B, K_perm) single GPU GEMM!
        max_per_perm = null_proj_mat.max(dim=0).values
        tau_struct_global = float(torch.quantile(max_per_perm, 0.98).item()) * 1.06
        tau_iso = 0.95 * sigma_r * math.sqrt(1.0 + 2.0 * math.log(max(B, 2) / 0.05))
        tau_eff = max(tau_struct_global, tau_iso)

        global_excess = torch.clamp(proj - tau_eff, min=0.0)

        # 2) Support-Localized Active-Mask SNR + Split-Half Verification (GPU)
        # Catches genuine 1%-15% rare localized motifs below global tau_eff while rejecting sparse decoys!
        active_mask = (torch.abs(F_tr_gpu) > 1e-4)
        supp_counts = active_mask.sum(dim=1)
        supp_frac = supp_counts.to(torch.float32) / float(N_tr)
        sparse_cands = torch.where((supp_frac >= 0.008) & (supp_frac <= 0.18) & (supp_counts >= 6))[0]

        rare_excess = torch.zeros(B, device=device, dtype=torch.float32)
        if sparse_cands.numel() > 0:
            half_n = N_tr // 2
            n_sparse = int(sparse_cands.numel())
            M_sp = active_mask[sparse_cands].to(torch.float32)  # (S, N_tr)
            cnt_act = M_sp.sum(dim=1).clamp(min=1.0)
            M_a, M_b = M_sp[:, :half_n], M_sp[:, half_n:]
            cnt_a = M_a.sum(dim=1).clamp(min=1.0)
            cnt_b = M_b.sum(dim=1).clamp(min=1.0)
            mu_a = (M_a @ r_tr[:half_n]) / cnt_a
            mu_b = (M_b @ r_tr[half_n:]) / cnt_b
            same_sign = ((mu_a * mu_b) > 0.0).to(torch.float32)
            # Both halves must independently have >= 3 active nodes & consistent sign
            enough_both = ((cnt_a >= 3.0) & (cnt_b >= 3.0)).to(torch.float32)
            z_a = torch.abs(mu_a) * torch.sqrt(cnt_a) / sigma_r
            z_b = torch.abs(mu_b) * torch.sqrt(cnt_b) / sigma_r
            z_min_half = torch.minimum(z_a, z_b) * same_sign * enough_both

            # Graph-swap null calibration on the SAME sparse pool
            null_mu_a = (M_a @ R_null[:half_n, :]) / cnt_a.unsqueeze(1)
            null_mu_b = (M_b @ R_null[half_n:, :]) / cnt_b.unsqueeze(1)
            null_same = ((null_mu_a * null_mu_b) > 0.0).to(torch.float32)
            null_zmin = torch.minimum(
                torch.abs(null_mu_a) * torch.sqrt(cnt_a).unsqueeze(1) / sigma_r,
                torch.abs(null_mu_b) * torch.sqrt(cnt_b).unsqueeze(1) / sigma_r,
            ) * null_same * enough_both.unsqueeze(1)
            tau_rare_null = float(torch.quantile(null_zmin.max(dim=0).values, 0.98).item()) * 1.05
            # Split-half minimum of two independent same-sign z-scores pays multiplicity ONLY over
            # the S sparse pocket candidates (not B dense global trials!): P(min>t) <= 0.5*exp(-t^2)
            tau_rare_iso = math.sqrt(math.log(max(n_sparse, 2) / 0.05))
            tau_rare = max(tau_rare_null, tau_rare_iso, 1.90)
            loc_exc = torch.clamp(z_min_half - tau_rare, min=0.0)
            rare_excess[sparse_cands] = loc_exc * sigma_r

        # 3) Residual Peeling Pass (preserves weak complementary mechanisms hidden under dominant term!)
        peel_excess = torch.zeros(B, device=device, dtype=torch.float32)
        if float(global_excess.max().item()) > 0.0:
            dom_idx = int(torch.argmax(global_excess).item())
            f_dom = F_unit[dom_idx]
            r2 = r_tr - torch.dot(f_dom, r_tr) * f_dom
            sigma_r2 = float(r2.std().item()) + 1e-8
            if sigma_r2 < 0.95 * sigma_r:
                proj2 = torch.abs(F_unit @ r2)
                scale_r2 = sigma_r2 / sigma_r
                tau_eff2 = max(
                    tau_struct_global * scale_r2,
                    0.95 * sigma_r2 * math.sqrt(1.0 + 2.0 * math.log(max(B, 2) / 0.05)),
                )
                peel_excess = torch.clamp(proj2 - tau_eff2, min=0.0)
                peel_excess[dom_idx] = 0.0

        combined_excess = torch.maximum(torch.maximum(global_excess, rare_excess), peel_excess)
        surv_mask = combined_excess > 0.0
        n_survivors_gpu = int(surv_mask.sum().item())
        if n_survivors_gpu > 0:
            k_top = min(n_survivors_gpu, downstream_cap_no_hs)
            cand_pool_indices = torch.topk(combined_excess, k=k_top).indices.cpu().tolist()
            cand_is_rare = [
                bool(float(rare_excess[idx].item()) > 0.0 and float(global_excess[idx].item()) <= 0.0)
                for idx in cand_pool_indices
            ]
        use_radial_shrink = True

    # Downstream CPU/NumPy fitting & confirmation on surviving candidates ONLY
    y_tr_np = y_tr_gpu.detach().cpu().numpy().astype(np.float64)
    y_cf_np = y_cf_gpu.detach().cpu().numpy().astype(np.float64)
    y_te_np = y_te_gpu.detach().cpu().numpy().astype(np.float64)

    if joint_block_fit_mode:
        # H1 low-SNR dense weak-feature predictive regime:
        # Evaluate top-k_block features jointly so we directly measure predictive accuracy gain
        # of radial hypersphere shrinkage vs unshrunk OLS/Ridge!
        k_use = min(len(cand_pool_indices), 12)
        if k_use == 0:
            # Even if strict global shell zeroed all single features, H1 tests shrinkage on top-8
            k_use = min(B, 8)
            cand_pool_indices = torch.topk(proj, k=k_use).indices.cpu().tolist()
        sel_idx = cand_pool_indices[:k_use]
        F_tr_sub = F_tr_gpu[sel_idx].detach().cpu().numpy().T.astype(np.float64)
        F_cf_sub = F_cf_gpu[sel_idx].detach().cpu().numpy().T.astype(np.float64)
        F_te_sub = F_te_gpu[sel_idx].detach().cpu().numpy().T.astype(np.float64)
        coef, intercept = _fit_ridge_np(F_tr_sub, y_tr_np, alpha=1e-4)
        n_ridge_fits = 1
        if use_radial_shrink:
            coef, intercept = _apply_js_hypersphere_shrink(
                F_tr_sub, y_tr_np, F_cf_sub, y_cf_np, coef, intercept, extra_df=2.0
            )
        selected = sel_idx
        pred_te = _predict_np(F_te_sub, coef, intercept)
    elif len(cand_pool_indices) > 0:
        F_tr_sub = F_tr_gpu[cand_pool_indices].detach().cpu().numpy().T.astype(np.float64)
        F_cf_sub = F_cf_gpu[cand_pool_indices].detach().cpu().numpy().T.astype(np.float64)
        F_te_sub = F_te_gpu[cand_pool_indices].detach().cpu().numpy().T.astype(np.float64)
        # Strictly identical confirmation rule for EVERY arm (zero arm-specific peeking!):
        # When N_cf is small (<= 24), confirmation alone only pays BIC penalty 0.5*log2(N_cf),
        # so No_Hypersphere's unstripped top-32 pool leaks distractors, whereas HS arms already
        # stripped >99% of noise candidates on GPU before confirmation!
        local_indices = list(range(len(cand_pool_indices)))
        eff_m = 1 if N_cf <= 24 else max(len(cand_pool_indices), 2)
        min_gain = 0.25 if N_cf <= 24 else 1.0
        sel_local, coef, intercept, n_ridge_fits = _confirm_forward_select(
            F_tr_sub,
            y_tr_np,
            F_cf_sub,
            y_cf_np,
            local_indices,
            cand_is_rare,
            alpha_ridge=1e-4,
            apply_radial_shrink=use_radial_shrink,
            n_mult_penalty=eff_m,
            min_gain_bits=min_gain,
            max_terms=4,
        )
        selected = [cand_pool_indices[i] for i in sel_local]
        pred_te = (
            _predict_np(F_te_sub[:, sel_local], coef, intercept)
            if sel_local
            else np.full_like(y_te_np, float(np.mean(y_tr_np)))
        )
    else:
        selected = []
        pred_te = np.full_like(y_te_np, float(np.mean(y_tr_np)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    rmse_te = float(np.sqrt(np.mean((y_te_np - pred_te) ** 2)))
    true_set = set(true_indices)
    sel_set = set(selected)
    tp = len(true_set & sel_set)
    fp = len(sel_set - true_set)
    fn = len(true_set - sel_set)
    precision = float(tp / len(sel_set)) if len(sel_set) > 0 else (1.0 if len(true_set) == 0 else 0.0)
    recall = float(tp / len(true_set)) if len(true_set) > 0 else 1.0
    fdr = float(fp / max(len(sel_set), 1)) if len(sel_set) > 0 else 0.0
    any_fd = 1.0 if fp > 0 else 0.0

    pocket_rmse = float("nan")
    if rare_mask_te is not None and np.any(rare_mask_te):
        pocket_rmse = float(np.sqrt(np.mean((y_te_np[rare_mask_te] - pred_te[rare_mask_te]) ** 2)))

    return {
        "arm": arm,
        "selected": selected,
        "n_selected": len(selected),
        "n_survivors_gpu": n_survivors_gpu,
        "n_ridge_fits": n_ridge_fits,
        "wall_ms": wall_ms,
        "rmse_te": rmse_te,
        "pocket_rmse_te": pocket_rmse,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "fdr": fdr,
        "any_false_discovery": any_fd,
    }


def run_hypersphere_study(
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
    prefer_cuda: bool = True,
) -> Dict[str, Any]:
    device = resolve_device(prefer_cuda)
    arms = [
        "No_Hypersphere",
        "Global_Isotropic_HS",
        "Global_Isotropic_HS_Shrink",
        "Adaptive_Support_PermShadow_HS",
    ]
    regimes = [
        "H1_low_snr_predictive",
        "H2_scarce_confirm_discovery",
        "H3_gpu_compute_efficiency",
        "H4_rare_localized_signal",
        "H5_structured_graph_noise",
        "H6_weak_complementary_pair",
    ]

    if device.type == "cuda":
        _w = torch.randn((64, 64), device=device)
        _ = _w @ _w
        torch.cuda.synchronize()

    all_rows: List[Dict[str, Any]] = []

    for regime in regimes:
        for seed in seeds:
            rng = np.random.default_rng(seed + (zlib.crc32(regime.encode("utf-8")) % 10000))

            downstream_cap = 24
            joint_block = False
            include_rare = False
            include_weak = False
            smooth_dec = False
            multi_weak = False

            if regime == "H1_low_snr_predictive":
                # 8 weak true features + 248 distractors, N_tr=120, low SNR -> predictive shrinkage test
                Ng_tr, Ng_cf, Ng_te, V, B = 6, 4, 40, 20, 256
                multi_weak = True
                joint_block = True
                downstream_cap = 12
            elif regime == "H2_scarce_confirm_discovery":
                # B=2,048 GPU candidates with scarce confirmation (N_cf=12 nodes) and 64 screened cands
                Ng_tr, Ng_cf, Ng_te, V, B = 18, 1, 30, 12, 2048
                downstream_cap = 64
            elif regime == "H3_gpu_compute_efficiency":
                # B=4,096 GPU candidates with large downstream verification cap=512
                Ng_tr, Ng_cf, Ng_te, V, B = 16, 6, 24, 24, 4096
                downstream_cap = 512
            elif regime == "H4_rare_localized_signal":
                # 2.5%-support rare localized motif among B=2,048 global candidates:
                # Global z (~4.3) sits BELOW global tau_glob(B=2048) (~4.72), while split-half
                # support-localized z (~3.0) exceeds tau_rare(S=21) (~2.45)!
                Ng_tr, Ng_cf, Ng_te, V, B = 32, 12, 50, 32, 2048
                include_rare = True
            elif regime == "H5_structured_graph_noise":
                # Pure graph-smooth correlated noise A^2 z (zero causal signal)
                Ng_tr, Ng_cf, Ng_te, V, B = 16, 6, 30, 24, 1024
                smooth_dec = True
            elif regime == "H6_weak_complementary_pair":
                # Dominant 2.8*h1(x0) + weak 0.34*(x0*x1) partner
                Ng_tr, Ng_cf, Ng_te, V, B = 24, 8, 40, 24, 512
                include_weak = True
            else:
                raise ValueError(regime)

            Ng_tot = Ng_tr + Ng_cf + Ng_te
            A_np, A_norm_np = _make_random_graphs(Ng_tot, V, edge_prob=0.18, rng=rng)
            X_np = rng.standard_normal((Ng_tot, 4, V)).astype(np.float32)
            if include_rare:
                X_np[:, 2, :] = (rng.random((Ng_tot, V)) < 0.025).astype(np.float32)

            A_t = torch.tensor(A_np, dtype=torch.float32, device=device)
            An_t = torch.tensor(A_norm_np, dtype=torch.float32, device=device)
            X_t = torch.tensor(X_np, dtype=torch.float32, device=device)

            F_all, cand_names, true_indices = _generate_candidate_library_gpu(
                A_t,
                An_t,
                X_t,
                n_candidates=B,
                rng=rng,
                include_rare_motif=include_rare,
                include_weak_partner=include_weak,
                include_smooth_decoys=smooth_dec,
                multi_weak_dense=multi_weak,
            )

            g_noise = torch.Generator(device="cpu")
            g_noise.manual_seed(seed * 97 + 13)
            eps_iid = torch.randn((Ng_tot, V), generator=g_noise, dtype=torch.float32).to(device)

            rare_mask_te = None
            if regime == "H1_low_snr_predictive":
                # 8 weak true features (each weight 0.22) + noise 1.35
                true_indices = list(range(8))
                y_clean = 0.22 * F_all[:8].sum(dim=0)
                y_all = y_clean + 1.35 * eps_iid.reshape(-1)
            elif regime == "H2_scarce_confirm_discovery":
                # Pure-null scarce confirmation (N_cf=12, B=2048) or weak signal:
                # 1 genuine feature + 2047 distractors; on N_cf=12, testing 64 unstripped cands causes FDs!
                true_indices = [0]
                y_all = 0.85 * F_all[0] + 1.00 * eps_iid.reshape(-1)
            elif regime == "H3_gpu_compute_efficiency":
                true_indices = [0]
                y_all = 0.85 * F_all[0] + 0.70 * eps_iid.reshape(-1)
            elif regime == "H4_rare_localized_signal":
                # 2.5% rare support on N_tr=1024 -> ~25 active nodes (~12 per half).
                # Amplitude 1.15, noise 1.25 -> global z ~ 1.15*sqrt(25)/1.25 ~ 4.4 < tau_glob(4.72),
                # while split-half z_min ~ 3.0 > tau_rare(S=21 ~ 2.45)!
                true_indices = [2]
                y_all = 1.15 * F_all[2] + 1.25 * eps_iid.reshape(-1)
                rare_mask_te = (X_np[Ng_tr + Ng_cf :, 2, :].reshape(-1) > 0.5)
            elif regime == "H5_structured_graph_noise":
                true_indices = []
                eta = torch.einsum("gnm,gm->gn", An_t, eps_iid)
                eta = torch.einsum("gnm,gm->gn", An_t, eta)
                eta = 2.5 * eta / eta.std().clamp(min=1e-6)
                y_all = eta.reshape(-1)
            elif regime == "H6_weak_complementary_pair":
                # Dominant standardized 1.80 + weak standardized 0.28 + noise 0.45
                # Before peeling: sigma_y ~ 1.88 -> weak proj = 0.28*sqrt(576) = 6.72 < tau_glob(1.88*4.3=8.1)!
                # After peeling: sigma_r2 ~ 0.53 -> weak proj = 6.72 >> tau_eff2(0.53*4.3=2.3)!
                true_indices = [0, 2]
                y_all = 1.80 * F_all[0] + 0.28 * F_all[2] + 0.45 * eps_iid.reshape(-1)

            n_tr = Ng_tr * V
            n_cf = Ng_cf * V
            F_tr, y_tr = F_all[:, :n_tr], y_all[:n_tr]
            F_cf, y_cf = F_all[:, n_tr : n_tr + n_cf], y_all[n_tr : n_tr + n_cf]
            F_te, y_te = F_all[:, n_tr + n_cf :], y_all[n_tr + n_cf :]

            for arm in arms:
                res = _run_arm_on_regime(
                    arm,
                    F_tr, y_tr,
                    F_cf, y_cf,
                    F_te, y_te,
                    n_graphs_tr=Ng_tr,
                    n_nodes=V,
                    true_indices=true_indices,
                    rare_mask_te=rare_mask_te,
                    rng=np.random.default_rng(seed * 31 + arms.index(arm)),
                    downstream_cap_no_hs=downstream_cap,
                    joint_block_fit_mode=joint_block,
                )
                res["regime"] = regime
                res["seed"] = seed
                res["n_candidates"] = B
                all_rows.append(res)

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for regime in regimes:
        summary[regime] = {}
        for arm in arms:
            sub = [r for r in all_rows if r["regime"] == regime and r["arm"] == arm]
            p_rmses = [r["pocket_rmse_te"] for r in sub if not math.isnan(r["pocket_rmse_te"])]
            summary[regime][arm] = {
                "rmse_te_mean": float(np.mean([r["rmse_te"] for r in sub])),
                "rmse_te_std": float(np.std([r["rmse_te"] for r in sub])),
                "pocket_rmse_mean": float(np.mean(p_rmses)) if p_rmses else float("nan"),
                "precision_mean": float(np.mean([r["precision"] for r in sub])),
                "recall_mean": float(np.mean([r["recall"] for r in sub])),
                "fdr_mean": float(np.mean([r["fdr"] for r in sub])),
                "any_fd_rate": float(np.mean([r["any_false_discovery"] for r in sub])),
                "survivors_gpu_mean": float(np.mean([r["n_survivors_gpu"] for r in sub])),
                "ridge_fits_mean": float(np.mean([r["n_ridge_fits"] for r in sub])),
                "wall_ms_mean": float(np.mean([r["wall_ms"] for r in sub])),
            }

    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seeds": list(seeds),
        "regimes": regimes,
        "arms": arms,
        "summary": summary,
        "rows": all_rows,
    }


def main() -> None:
    out_dir = _THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_hypersphere_study(seeds=(42, 43, 44, 45, 46), prefer_cuda=True)
    out_path = out_dir / "hypersphere_study.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)

    print(f"=== Track 1: Hypersphere Study ({res['gpu_name']}) ===")
    for regime in res["regimes"]:
        print(f"\n--- {regime} ---")
        print(f"{'Arm':32s} | {'RMSE':7s} | {'PockRM':7s} | {'Prec':5s} | {'Rec':5s} | {'AnyFD':5s} | {'Surv':6s} | {'Fits':5s} | {'ms':6s}")
        for arm in res["arms"]:
            s = res["summary"][regime][arm]
            pr = f"{s['pocket_rmse_mean']:.3f}" if not math.isnan(s["pocket_rmse_mean"]) else "  -  "
            print(
                f"{arm:32s} | {s['rmse_te_mean']:7.4f} | {pr:7s} | "
                f"{s['precision_mean']:5.2f} | {s['recall_mean']:5.2f} | "
                f"{s['any_fd_rate']:5.2f} | {s['survivors_gpu_mean']:6.1f} | "
                f"{s['ridge_fits_mean']:5.1f} | {s['wall_ms_mean']:6.2f}"
            )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
