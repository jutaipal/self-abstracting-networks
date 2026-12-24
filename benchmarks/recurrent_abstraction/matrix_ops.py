"""Shared pure-NumPy matrix primitives reused identically across Track 1 and Track 2.

Contains:
  - _sym_inv_sqrt: unique symmetric inverse square root Sigma^{-1/2}
  - _fit_ridge_half: centered standardized ridge + exact sandwich variance + Sigma^{-1/2} t-stats
  - _fit_ridge_robust: 1-step IRLS Huber-robust ridge + exact sandwich variance + Sigma^{-1/2} t-stats
  - _kfold_zero_grounded_gate: exact K-fold U-statistic zero-grounded Empirical-Bayes gate
  - _resolve_families & _kfold_readout_with_hasse: reversible two-level Matrix Hasse Cover readout
"""

from __future__ import annotations

import numpy as np


def _sym_inv_sqrt(S: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Unique symmetric inverse square root S^{-1/2} = Q diag(lam^{-1/2}) Q^T."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (S + S.T))
    eigvals = np.maximum(eigvals, eps)
    return (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T


def _fit_ridge_half(
    Z: np.ndarray,
    Y: np.ndarray,
    lam: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centered standardized ridge fit + exact multivariate-whitened t-stats on one fold."""
    n, M = Z.shape
    C = Y.shape[1]
    z_mean = Z.mean(axis=0)
    y_mean = Y.mean(axis=0)
    Z_c = Z - z_mean[None, :]
    Y_c = Y - y_mean[None, :]

    col_rms = np.sqrt(np.mean(Z_c * Z_c, axis=0))
    alive = col_rms > 1e-4
    scale = np.where(alive, col_rms, 1.0)
    Z_std = np.where(alive[None, :], Z_c / scale[None, :], 0.0)

    G = Z_std.T @ Z_std + lam * np.eye(M)
    P = np.linalg.inv(G)
    B_std = P @ (Z_std.T @ Y_c)
    B_std[~alive] = 0.0

    var_std = np.maximum(0.0, np.diag(P) - lam * np.sum(P * P, axis=1))
    var_std[~alive] = 0.0

    Y_hat = Z_std @ B_std
    resid = Y_c - Y_hat
    df = float(np.sum(alive) - lam * np.sum(np.diag(P)[alive]))
    denom = max(1.0, n - max(0.0, df))
    Sigma = (resid.T @ resid) / denom + 1e-6 * np.eye(C)
    W_white = _sym_inv_sqrt(Sigma)

    t_stats = np.zeros((M, C), dtype=np.float64)
    ok = alive & (var_std > 1e-10)
    t_stats[ok] = (B_std[ok] / np.sqrt(var_std[ok])[:, None]) @ W_white

    B_raw = np.zeros((M, C), dtype=np.float64)
    B_raw[alive] = B_std[alive] / scale[alive, None]
    intercept = y_mean - z_mean @ B_raw
    return B_raw, intercept, t_stats, W_white, Z_c, Y_c


def _fit_ridge_robust(
    Z: np.ndarray,
    Y: np.ndarray,
    lam: float = 4.0,
    huber_k: float = 4.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centered standardized ridge + 1-step IRLS Huber reweighting + symmetric Sigma^{-1/2} whitening."""
    n, M = Z.shape
    C = Y.shape[1]
    B_raw, intercept, t_stats, W_white, Z_c, Y_c = _fit_ridge_half(Z, Y, lam=lam)
    resid = (Z @ B_raw + intercept[None, :]) - Y
    r_norm = np.sqrt(np.sum(resid * resid, axis=1) + 1e-12)
    med = float(np.median(r_norm)) + 1e-8
    w = np.minimum(1.0, (huber_k * med) / r_norm)
    if float(np.min(w)) >= 0.99:
        return B_raw, intercept, t_stats, W_white, Z_c, Y_c

    w_sum = float(np.sum(w))
    z_mean = (w @ Z) / w_sum
    y_mean = (w @ Y) / w_sum
    Z_cw = Z - z_mean[None, :]
    Y_cw = Y - y_mean[None, :]
    sw = np.sqrt(w)
    Zw = Z_cw * sw[:, None]
    Yw = Y_cw * sw[:, None]

    col_rms = np.sqrt(np.sum(Zw * Zw, axis=0) / w_sum)
    alive = col_rms > 1e-4
    scale = np.where(alive, col_rms, 1.0)
    Z_std = np.where(alive[None, :], Zw / scale[None, :], 0.0)

    G = Z_std.T @ Z_std + lam * np.eye(M)
    P = np.linalg.inv(G)
    B_std = P @ (Z_std.T @ Yw)
    B_std[~alive] = 0.0

    var_std = np.maximum(0.0, np.diag(P) - lam * np.sum(P * P, axis=1))
    var_std[~alive] = 0.0

    res_w = Yw - Z_std @ B_std
    df = float(np.sum(alive) - lam * np.sum(np.diag(P)[alive]))
    eff_n = max(1.0, w_sum - max(0.0, df))
    Sigma = (res_w.T @ res_w) / eff_n + 1e-6 * np.eye(C)
    W_white = _sym_inv_sqrt(Sigma)

    t_stats = np.zeros((M, C), dtype=np.float64)
    ok = alive & (var_std > 1e-10)
    t_stats[ok] = (B_std[ok] / np.sqrt(var_std[ok])[:, None]) @ W_white

    B_raw = np.zeros((M, C), dtype=np.float64)
    B_raw[alive] = B_std[alive] / scale[alive, None]
    intercept = y_mean - z_mean @ B_raw
    return B_raw, intercept, t_stats, W_white, Z_cw, Y_cw


def _kfold_zero_grounded_gate(
    t_list: list[np.ndarray],
    c_fdr: float = 3.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact K-fold U-statistic zero-grounded Empirical-Bayes gate across K disjoint folds."""
    K = len(t_list)
    M, C = t_list[0].shape
    if M == 0 or C == 0 or K < 2:
        return np.zeros(M, dtype=np.float64), np.zeros(M, dtype=np.float64)
    sum_t = np.sum(t_list, axis=0)
    sum_sq = np.sum([np.sum(t * t, axis=1) for t in t_list], axis=0)
    agree = (np.sum(sum_t * sum_t, axis=1) - sum_sq) / np.sqrt(2.0 * K * (K - 1))

    tau = c_fdr * np.sqrt(float(C))
    neg = -agree[agree < 0.0]
    if neg.size > 0:
        tau = max(tau, float(np.max(neg)))
    pi = np.where(agree > tau, (agree - tau) / np.maximum(agree, 1e-12), 0.0)
    return pi, agree


def _resolve_families(
    M: int,
    W: np.ndarray,
    family_ids: np.ndarray | None,
) -> list[np.ndarray]:
    groups: list[np.ndarray] = []
    if family_ids is not None and len(family_ids) > 0:
        f_full = np.full(M, -1, dtype=np.int64)
        f_full[: len(family_ids)] = family_ids[:M]
        for fid in sorted(set(int(x) for x in f_full if x >= 0)):
            idx = np.where(f_full == fid)[0]
            if idx.size >= 2:
                groups.append(idx)
        return groups

    if M >= 2:
        cos_m = np.abs(W.T @ W)
        np.fill_diagonal(cos_m, 0.0)
        visited = np.zeros(M, dtype=bool)
        for i in range(M):
            if visited[i]:
                continue
            nbrs = np.where((cos_m[i] > 0.65) & (~visited))[0]
            if nbrs.size > 0:
                comp = np.concatenate([[i], nbrs])
                visited[comp] = True
                groups.append(comp)
    return groups


def _kfold_readout_with_hasse(
    Z_folds: list[np.ndarray],
    Y_folds: list[np.ndarray],
    W: np.ndarray,
    family_ids: np.ndarray | None,
    lam: float = 4.0,
    use_hasse: bool = True,
    use_robust: bool = True,
    c_fdr: float = 3.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Exact K-fold U-stat gated readout with optional reversible two-level Matrix Hasse Cover."""
    K = len(Z_folds)
    M = Z_folds[0].shape[1]
    C = Y_folds[0].shape[1]
    fit_fn = _fit_ridge_robust if use_robust else _fit_ridge_half

    Z_all = np.vstack(Z_folds)
    Y_all = np.vstack(Y_folds)
    y_mean_all = Y_all.mean(axis=0)
    z_mean_all = Z_all.mean(axis=0)

    t_mem = [fit_fn(Z_folds[k], Y_folds[k], lam=lam)[2] for k in range(K)]
    pi_mem, _ = _kfold_zero_grounded_gate(t_mem, c_fdr=c_fdr)

    families = _resolve_families(M, W, family_ids) if use_hasse else []

    if not families:
        active = pi_mem > 0.0
        B_exec = np.zeros((M, C), dtype=np.float64)
        B_oof = [np.zeros((M, C), dtype=np.float64) for _ in range(K)]
        if np.any(active):
            B_a, _, _, _, _, _ = fit_fn(Z_all[:, active], Y_all, lam=lam * 0.5)
            B_exec[active] = B_a * pi_mem[active, None]
            for k in range(K):
                Zk_tr = np.vstack([Z_folds[j] for j in range(K) if j != k])
                Yk_tr = np.vstack([Y_folds[j] for j in range(K) if j != k])
                Bk_a, _, _, _, _, _ = fit_fn(Zk_tr[:, active], Yk_tr, lam=lam * 0.5)
                B_oof[k][active] = Bk_a * pi_mem[active, None]
        intercept = y_mean_all - z_mean_all @ B_exec
        return B_exec, intercept, pi_mem, B_oof

    in_any_fam = np.zeros(M, dtype=bool)
    for g in families:
        in_any_fam[g] = True
    ungrouped = np.where(~in_any_fam)[0]

    n_un = int(ungrouped.size)
    n_fam = len(families)
    M_top = n_un + n_fam
    H_top = np.zeros((M, M_top), dtype=np.float64)
    for idx_u, col in enumerate(ungrouped):
        H_top[col, idx_u] = 1.0
    for idx_f, g in enumerate(families):
        H_top[g, n_un + idx_f] = 1.0

    Z_top_folds = [Zf @ H_top for Zf in Z_folds]
    Z_top_all = Z_all @ H_top

    t_top = [fit_fn(Z_top_folds[k], Y_folds[k], lam=lam)[2] for k in range(K)]
    pi_top, _ = _kfold_zero_grounded_gate(t_top, c_fdr=c_fdr)
    top_act = pi_top > 0.0

    R_gen_folds = [Yf - Yf.mean(axis=0, keepdims=True) for Yf in Y_folds]
    if np.any(top_act):
        for k in range(K):
            Zk_tr = np.vstack([Z_top_folds[j] for j in range(K) if j != k])
            Yk_tr = np.vstack([Y_folds[j] for j in range(K) if j != k])
            Bk_ta, _, _, _, _, _ = fit_fn(Zk_tr[:, top_act], Yk_tr, lam=lam * 0.5)
            Bk_scaled = Bk_ta * pi_top[top_act, None]
            int_adj = Yk_tr.mean(axis=0) - Zk_tr[:, top_act].mean(axis=0) @ Bk_scaled
            R_gen_folds[k] = Y_folds[k] - (Z_top_folds[k][:, top_act] @ Bk_scaled + int_adj[None, :])

    fam_members = np.concatenate(families)
    t_child = [fit_fn(Z_folds[k][:, fam_members], R_gen_folds[k], lam=lam)[2] for k in range(K)]
    pi_child_sub, _ = _kfold_zero_grounded_gate(t_child, c_fdr=c_fdr)
    pi_child = np.zeros(M, dtype=np.float64)
    pi_child[fam_members] = pi_child_sub

    active_mem_only = pi_mem > 0.0
    child_idx = np.where(pi_child > 0.0)[0]
    if np.any(top_act) or child_idx.size > 0:
        H_comb_cols = []
        pi_comb_vals = []
        for idx_t in np.where(top_act)[0]:
            H_comb_cols.append(H_top[:, idx_t])
            pi_comb_vals.append(pi_top[idx_t])
        for idx_c in child_idx:
            e_c = np.zeros(M, dtype=np.float64)
            e_c[idx_c] = 1.0
            H_comb_cols.append(e_c)
            pi_comb_vals.append(pi_child[idx_c])
        H_comb = np.column_stack(H_comb_cols)
        pi_comb = np.array(pi_comb_vals, dtype=np.float64)

        err_hasse = 0.0
        err_mem = 0.0
        B_oof_hasse = []
        B_oof_mem = []
        for k in range(K):
            Zk_tr = np.vstack([Z_folds[j] for j in range(K) if j != k])
            Yk_tr = np.vstack([Y_folds[j] for j in range(K) if j != k])
            Zk_va = Z_folds[k]
            Yk_va = Y_folds[k]

            Bh_c, _, _, _, _, _ = fit_fn(Zk_tr @ H_comb, Yk_tr, lam=lam * 0.5)
            Bh_m = H_comb @ (Bh_c * pi_comb[:, None])
            int_h = Yk_tr.mean(axis=0) - Zk_tr.mean(axis=0) @ Bh_m
            err_hasse += float(np.mean((Zk_va @ Bh_m + int_h[None, :] - Yk_va) ** 2))
            B_oof_hasse.append(Bh_m)

            Bm = np.zeros((M, C), dtype=np.float64)
            if np.any(active_mem_only):
                Bm_a, _, _, _, _, _ = fit_fn(Zk_tr[:, active_mem_only], Yk_tr, lam=lam * 0.5)
                Bm[active_mem_only] = Bm_a * pi_mem[active_mem_only, None]
            int_m = Yk_tr.mean(axis=0) - Zk_tr.mean(axis=0) @ Bm
            err_mem += float(np.mean((Zk_va @ Bm + int_m[None, :] - Yk_va) ** 2))
            B_oof_mem.append(Bm)

        if err_hasse <= err_mem * 1.005:
            B_c_full, _, _, _, _, _ = fit_fn(Z_all @ H_comb, Y_all, lam=lam * 0.5)
            B_exec = H_comb @ (B_c_full * pi_comb[:, None])
            pi_eff = np.maximum(H_top @ pi_top, pi_child)
            intercept = y_mean_all - z_mean_all @ B_exec
            return B_exec, intercept, pi_eff, B_oof_hasse

        B_exec = np.zeros((M, C), dtype=np.float64)
        if np.any(active_mem_only):
            Bm_full, _, _, _, _, _ = fit_fn(Z_all[:, active_mem_only], Y_all, lam=lam * 0.5)
            B_exec[active_mem_only] = Bm_full * pi_mem[active_mem_only, None]
        intercept = y_mean_all - z_mean_all @ B_exec
        return B_exec, intercept, pi_mem, B_oof_mem

    zeros = np.zeros((M, C), dtype=np.float64)
    return zeros, y_mean_all.copy(), np.zeros(M, dtype=np.float64), [zeros.copy() for _ in range(K)]
