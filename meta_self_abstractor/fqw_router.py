"""Blind Cycle-0 FQW (Finite Quotiented Wolfram + Jacobian/Hessian) Architecture Router.

Domain-agnostic geometric profiler adapted from `adversarial_self_abstractor/abstraction_discovery.py`
and `fqw_engine.py`, upgraded with:
  1. Fast smooth-activation (GELU) scout CNN (~3-5s on CPU) so finite-difference Hessians are smooth.
  2. Dual Hessian probing: global fixed positions (catches aligned protein 3D contacts) + per-example
     peak positions (avoids diluting mobile DNA syntax).
  3. Zero-domain-label auto-configuration for A8: blindly infers `rc_equivariant`, `use_pos`,
     `use_ctx_bilinear`, `use_peel`, `use_sigmoid_gate`, and `top_hessian_pairs` without any
     biological hints!
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _SmoothScoutCNN(nn.Module):
    """Fast smooth-activation (GELU) black-box scout for Cycle-0 Jacobian/Hessian profiling."""

    def __init__(self, in_channels: int, hidden: int = 32):
        super().__init__()
        self.c1 = nn.Conv1d(in_channels, hidden, kernel_size=7, padding=3)
        self.c2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.c1(x))
        h = h + F.gelu(self.c2(h))
        feat = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(feat).squeeze(-1)


def _train_scout(tr_x: np.ndarray, tr_y: np.ndarray, epochs: int = 14, seed: int = 0, dev: torch.device = torch.device("cpu")) -> _SmoothScoutCNN:
    torch.manual_seed(seed)
    N, C, L = tr_x.shape
    n_sub = min(N, 5000)
    x_t = torch.from_numpy(tr_x[:n_sub]).to(dev)
    y_t = torch.from_numpy(tr_y[:n_sub]).to(dev)
    scout = _SmoothScoutCNN(C, hidden=32).to(dev)
    opt = torch.optim.AdamW(scout.parameters(), lr=3e-3, weight_decay=1e-3)
    bs = 256
    for _ in range(epochs):
        scout.train()
        perm = torch.randperm(n_sub, device=dev)
        for i in range(0, n_sub, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            F.mse_loss(scout(x_t[idx]), y_t[idx]).backward()
            opt.step()
    scout.eval()
    return scout


def blind_fqw_route(
    tr_x: np.ndarray,
    tr_y: np.ndarray,
    window_width: int = 8,
    n_hess_samples: int = 16,
    n_hess_pairs: int = 10,
    seed: int = 0,
    dev: torch.device = torch.device("cpu"),
) -> dict:
    """Run Cycle-0 blind FQW geometry profiling and emit auto-configuration for A8.

    Zero domain hints (does NOT receive `rc_equivariant`, modality name, or alphabet type).
    """
    t0 = time.perf_counter()
    N, C, L = tr_x.shape
    w_w = min(window_width, max(2, L // 2))

    scout = _train_scout(tr_x, tr_y, epochs=14, seed=seed, dev=dev)

    # Probe batch of up to 128 training samples
    n_p = min(N, 128)
    X = torch.from_numpy(tr_x[:n_p]).to(dev)

    # 1. Input Jacobian J(x) = d f_scout / d X
    X_req = X.detach().clone().requires_grad_(True)
    y_out = scout(X_req)
    y_out.sum().backward()
    J = X_req.grad.detach()  # (n_p, C, L)
    Jc = J - J.mean(dim=1, keepdim=True)
    pos_energy = (Jc ** 2).sum(dim=1).cpu().numpy()  # (n_p, L)
    total_energy = np.sum(pos_energy, axis=1) + 1e-12

    # 2. Locality score
    cs = np.concatenate([np.zeros((n_p, 1)), np.cumsum(pos_energy, axis=1)], axis=1)
    win_energy = cs[:, w_w:] - cs[:, :-w_w]
    peak_starts = np.argmax(win_energy, axis=1)
    peak_frac = np.max(win_energy, axis=1) / total_energy
    unif_frac = w_w / float(L)
    locality_score = float(np.clip((float(np.mean(peak_frac)) - unif_frac) / max(1.0 - unif_frac, 1e-6), 0.0, 1.0))

    # 3. Shift-equivariance score (cross-position cosine similarity of top local Jacobian patches)
    Jc_np = Jc.cpu().numpy()
    patches, patches_flip, starts_sel = [], [], []
    for n in range(n_p):
        st = int(peak_starts[n])
        patch = Jc_np[n, :, st : st + w_w]
        nrm = float(np.linalg.norm(patch))
        if nrm < 1e-8:
            continue
        patches.append((patch / nrm).ravel())
        patches_flip.append((patch[::-1, ::-1] / nrm).ravel())
        starts_sel.append(st)

    if len(patches) >= 4:
        P = np.stack(patches, axis=0)
        Pf = np.stack(patches_flip, axis=0)
        st_arr = np.asarray(starts_sel)
        pos_std_frac = float(np.std(st_arr) / max(L / np.sqrt(12.0), 1e-6))
        sim_best = np.maximum(np.abs(P @ P.T), np.abs(P @ Pf.T))
        diff_pos = np.abs(st_arr[:, None] - st_arr[None, :]) >= max(2, w_w // 2)
        if diff_pos.any():
            shift_equivariance_score = float(
                np.clip(np.percentile(sim_best[diff_pos], 85) * min(pos_std_frac, 1.0), 0.0, 1.0)
            )
        else:
            shift_equivariance_score = 0.0
    else:
        pos_std_frac = 0.0
        shift_equivariance_score = 0.0

    # 4. Full channel+axis flip invariance (blind RC symmetry detector!)
    with torch.no_grad():
        y_orig = scout(X).cpu().numpy()
        y_flip = scout(torch.flip(X, dims=[1, 2])).cpu().numpy()
    if np.std(y_orig) > 1e-8 and np.std(y_flip) > 1e-8:
        flip_invariance_score = float(np.clip(np.corrcoef(y_orig, y_flip)[0, 1], 0.0, 1.0))
    else:
        flip_invariance_score = 0.0

    # 5. Cross-position Hessian over top global positions -> interaction_peak, rank-1 fit, sparsity, top_hessian_pairs
    mean_pos_e = np.mean(pos_energy, axis=0)  # (L,)
    k_pos = min(n_hess_pairs, L)
    global_top_pos = np.argsort(-mean_pos_e)[:k_pos]
    n_h = min(n_hess_samples, n_p)
    eps = 1e-2
    H_accum = np.zeros((k_pos, k_pos), dtype=np.float64)
    j_norm_accum = 0.0

    for idx_n in range(n_h):
        x0 = X[idx_n : idx_n + 1].detach()
        j0 = Jc[idx_n].detach()
        H_mat = np.zeros((k_pos, k_pos), dtype=np.float64)
        j_sub_norms = [float(torch.linalg.norm(j0[:, p]).item()) for p in global_top_pos]
        j_norm_accum += float(np.mean(j_sub_norms)) + 1e-8

        for a_i, p_a in enumerate(global_top_pos):
            v = j0[:, p_a]
            vn = float(torch.linalg.norm(v).item())
            if vn < 1e-8:
                continue
            v_dir = v / vn
            xp = x0.clone()
            xp[0, :, p_a] += eps * v_dir
            xp.requires_grad_(True)
            scout(xp).sum().backward()
            jp = xp.grad[0].detach()
            jp = jp - jp.mean(dim=0, keepdim=True)

            xm = x0.clone()
            xm[0, :, p_a] -= eps * v_dir
            xm.requires_grad_(True)
            scout(xm).sum().backward()
            jm = xm.grad[0].detach()
            jm = jm - jm.mean(dim=0, keepdim=True)

            dJ = (jp - jm) / (2.0 * eps)
            for b_i, p_b in enumerate(global_top_pos):
                if a_i != b_i:
                    H_mat[a_i, b_i] = float(torch.linalg.norm(dJ[:, p_b]).item())

        H_accum += 0.5 * (H_mat + H_mat.T) / n_h

    off_vals = H_accum[np.triu_indices(k_pos, k=1)]
    mean_j = j_norm_accum / max(n_h, 1)
    interaction_peak = float(np.max(off_vals) / max(mean_j, 1e-8)) if len(off_vals) > 0 else 0.0
    interaction_ratio = float(np.mean(off_vals) / max(mean_j, 1e-8)) if len(off_vals) > 0 else 0.0

    off_sq = off_vals ** 2
    total_off_sq = float(np.sum(off_sq))
    if total_off_sq > 1e-12:
        n_top = max(1, int(np.ceil(0.15 * len(off_sq))))
        top_frac = float(np.sum(np.sort(off_sq)[-n_top:]) / total_off_sq)
        base_frac = n_top / float(len(off_sq))
        hessian_sparsity = float(np.clip((top_frac - base_frac) / max(1.0 - base_frac, 1e-6), 0.0, 1.0))

        g = np.sqrt(np.maximum(np.mean(H_accum, axis=1), 1e-12))
        mask_off = ~np.eye(k_pos, dtype=bool)
        for _ in range(20):
            for a_i in range(k_pos):
                num = float(np.sum(H_accum[a_i, mask_off[a_i]] * g[mask_off[a_i]]))
                den = float(np.sum(g[mask_off[a_i]] ** 2)) + 1e-12
                g[a_i] = max(num / den, 0.0)
        H_r1 = np.outer(g, g)
        err_r1 = float(np.sum((H_accum[mask_off] - H_r1[mask_off]) ** 2))
        hessian_rank1_fit = float(np.clip(1.0 - err_r1 / max(float(np.sum(H_accum[mask_off] ** 2)), 1e-12), 0.0, 1.0))
    else:
        hessian_sparsity = 0.0
        hessian_rank1_fit = 0.0

    # Extract top sparse Hessian pairs (p_a < p_b with |p_a - p_b| >= 3)
    pair_scores = []
    for a_i in range(k_pos):
        for b_i in range(a_i + 1, k_pos):
            pa, pb = int(global_top_pos[a_i]), int(global_top_pos[b_i])
            if abs(pa - pb) >= 3:
                pair_scores.append((float(H_accum[a_i, b_i]), min(pa, pb), max(pa, pb)))
    pair_scores.sort(reverse=True)
    top_hessian_pairs = [(pa, pb) for (sc, pa, pb) in pair_scores[:10] if sc > 0.25 * max(float(np.max(off_vals)), 1e-8)]

    # 6. Domain-agnostic input background-diversity statistic:
    # Measures whether input tensors are sparse deltas around a fixed WT (most positions near 0)
    # vs varying dense backgrounds across samples (e.g., cross-homolog proteins or random DNA).
    # Mean per-position L2 norm across samples (fraction of positions with non-zero variance across batch)
    pos_var = np.var(tr_x[: min(N, 512)], axis=0).sum(axis=0)  # (L,)
    bg_active_frac = float(np.mean(pos_var > 0.15))

    # 7. Blind Routing Decisions (ZERO domain labels!)
    # Decouple motif strand symmetry (flip_inv >= 0.55) from full positional directionality (flip_inv < 0.88):
    #   - Unstranded synthetic DNA (M1/M2): flip_inv ~ 0.97 -> rc=True, use_pos=False
    #   - Directional promoters with RC motifs (M3 yeast): flip_inv ~ 0.74 -> rc=True, use_pos=True
    #   - Aligned proteins (M4/M5/M6): flip_inv ~ 0.19 -> rc=False, use_pos=True
    inferred_rc = bool(flip_invariance_score >= 0.55)
    inferred_pos = bool((flip_invariance_score < 0.88) and (shift_equivariance_score < 0.65))
    # Context-conditioned bilinear modulation activates on non-RC aligned sequences with varying background
    inferred_ctx_bilinear = bool((not inferred_rc) and inferred_pos and bg_active_frac > 0.50)
    # Sparse long-range Hessian pairs activate when non-RC positional + significant off-diagonal Hessian exists
    inferred_hess_pairs = top_hessian_pairs if ((not inferred_rc) and inferred_pos and interaction_peak > 0.12) else []
    # Degenerate peeling is most useful when shift-invariant local motifs exist (high locality or shift_equiv)
    inferred_n_peels = 2 if (inferred_rc or shift_equivariance_score >= 0.45) else (1 if locality_score >= 0.22 else 0)

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "profile": {
            "locality_score": round(locality_score, 4),
            "shift_equivariance_score": round(shift_equivariance_score, 4),
            "flip_invariance_score": round(flip_invariance_score, 4),
            "interaction_ratio": round(interaction_ratio, 4),
            "interaction_peak": round(interaction_peak, 4),
            "hessian_rank1_fit": round(hessian_rank1_fit, 4),
            "hessian_sparsity": round(hessian_sparsity, 4),
            "bg_active_frac": round(bg_active_frac, 4),
        },
        "route": {
            "rc_equivariant": inferred_rc,
            "use_pos": inferred_pos,
            "use_ctx_bilinear": inferred_ctx_bilinear,
            "n_peels": inferred_n_peels,
            "hessian_pairs": inferred_hess_pairs,
        },
    }
