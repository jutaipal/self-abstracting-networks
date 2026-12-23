"""Minimal Twin-Replica Feedback Network (TwinFeedbackNet) and matched baselines.

Four coupled matrix operations (no external heuristic searchers):
  1. Exact fast readout + shared/private RRR decomposition separately on twin halves (D1, D2).
  2. Zero-grounded, self-calibrating cross-replica agreement gate (with smooth EB shrinkage)
     for both shared feature activity and orthogonal private context exceptions.
  3. Top-down confirmed residual feedback + symmetric cross-replica residual operator
     H_twin = 0.5 * (C1 C2^T + C2 C1^T) with bounded surprise weighting to seed dormant
     plastic slots strictly along directions that replicate across both D1 and D2.
  4. Twin-averaged VarPro detector refinement with elastic stability tether on prior slots
     and seamless mid-training prior slot expansion.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np

from data import BETA_ACT, Track1Problem, normalize_cols, softplus_act, softplus_grad


@dataclass
class FittedModel:
    name: str
    W: np.ndarray              # (d, M) unit detector columns
    theta: np.ndarray          # (M,) thresholds
    B: np.ndarray              # (M, C) executable readout weights
    intercept: np.ndarray      # (C,)
    pi_shared: np.ndarray      # (M,) executable shared permissions in [0, 1]
    pi_priv: np.ndarray        # (M,) executable private permissions in [0, 1]
    shared_rank: int
    fit_seconds: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = softplus_act(X @ self.W - self.theta[None, :])
        return Z @ self.B + self.intercept[None, :]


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
    """Exact centered standardized ridge fit + exact multivariate-whitened t-stats on one half.

    Whitening by the unique symmetric residual covariance inverse square root Sigma^{-1/2}
    ensures t_stats[m, :] ~ N(0, I_C) under ANY correlated multivariate null (including
    whole-label permutations of low-rank multi-context targets).
    """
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

    # Exact sandwich variance: diag(P (Z^T Z) P) = diag(P) - lam * row_sum(P^2)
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


def _zero_grounded_gate(
    t1: np.ndarray,
    t2: np.ndarray,
    c_fdr: float = 3.8,
    use_neg_symmetry: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-replica zero-grounded Empirical-Bayes gate from independent whitened t-stats.

    t1, t2: (M, K) independent N(0, I_K) rows under the null.
    Agreement a_m = <t1_m, t2_m> has mean 0, variance K, and is symmetric around 0 under null.
    Threshold tau = max(c_fdr * sqrt(K), max_{a_j < 0} (-a_j)) strictly zeros noise/decoys.
    Above tau, positive-part moment shrinkage pi_m = (a_m - tau) / a_m gives smooth EB weight.
    """
    M, K = t1.shape
    if K == 0 or M == 0:
        return np.zeros(M, dtype=np.float64), np.zeros(M, dtype=np.float64)
    agree = np.sum(t1 * t2, axis=1)
    tau = c_fdr * np.sqrt(float(K))
    if use_neg_symmetry:
        neg = -agree[agree < 0.0]
        if neg.size > 0:
            tau = max(tau, float(np.max(neg)))
    pi = np.where(agree > tau, (agree - tau) / np.maximum(agree, 1e-12), 0.0)
    return pi, agree


def _select_shared_private_readout(
    Z1: np.ndarray,
    Y1: np.ndarray,
    Z2: np.ndarray,
    Y2: np.ndarray,
    lam: float = 4.0,
    use_abstraction: bool = True,
    c_fdr_shared: float = 3.8,
    c_fdr_priv: float = 3.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Op 1 + Op 2: Exact fast readout + cross-replica shared/private RRR & zero-grounded gating.

    Feature admission is gated FIRST on the rotation-invariant, whitened cross-replica score
    a_m = <t1_m, t2_m> (zero selection bias from any estimated subspace V). Only among confirmed
    features do we decompose B into shared rank-r RRR + gated sparse private exceptions.
    """
    M = Z1.shape[1]
    C = Y1.shape[1]
    B1_raw, _, t1, _, Z1_c, Y1_c = _fit_ridge_half(Z1, Y1, lam=lam)
    B2_raw, _, t2, _, Z2_c, Y2_c = _fit_ridge_half(Z2, Y2, lam=lam)

    # Rotation-invariant, leak-free feature confirmation gate across all M slots
    pi_feat, _ = _zero_grounded_gate(t1, t2, c_fdr=c_fdr_shared, use_neg_symmetry=True)
    active = pi_feat > 0.0

    z_mean = 0.5 * (Z1.mean(axis=0) + Z2.mean(axis=0))
    y_mean = 0.5 * (Y1.mean(axis=0) + Y2.mean(axis=0))

    if not np.any(active):
        zeros = np.zeros((M, C), dtype=np.float64)
        return zeros, y_mean.copy(), zeros, zeros, np.zeros(M), np.zeros(M), 0

    # Clean refit on confirmed active subset only (removes correlated-decoy shrinkage bias)
    B1_a, _, t1_a, Ww1, _, _ = _fit_ridge_half(Z1[:, active], Y1, lam=lam * 0.5)
    B2_a, _, t2_a, Ww2, _, _ = _fit_ridge_half(Z2[:, active], Y2, lam=lam * 0.5)

    if not use_abstraction:
        B_h1 = np.zeros((M, C), dtype=np.float64)
        B_h2 = np.zeros((M, C), dtype=np.float64)
        B_exec = np.zeros((M, C), dtype=np.float64)
        B_h1[active] = B1_a * pi_feat[active, None]
        B_h2[active] = B2_a * pi_feat[active, None]
        B_exec[active] = 0.5 * (B_h1[active] + B_h2[active])
        intercept = y_mean - z_mean @ B_exec
        return B_exec, intercept, B_h1, B_h2, pi_feat, np.zeros(M), C

    # Shared context subspace from confirmed active predictions on each half
    pred1 = Z1_c[:, active] @ B1_a
    pred2 = Z2_c[:, active] @ B2_a
    _, _, Vt1 = np.linalg.svd(pred1, full_matrices=False)
    _, _, Vt2 = np.linalg.svd(pred2, full_matrices=False)
    _, _, Vt_joint = np.linalg.svd(np.vstack([pred1, pred2]), full_matrices=False)

    best_err = np.inf
    best_pack = None
    act_indices = np.where(active)[0]
    n_act = int(act_indices.size)
    max_r = min(C, n_act)

    # Also test private deviations using whitened t-stats in the orthogonal complement of V_r
    for r in range(1, max_r + 1):
        V_j = Vt_joint[:r].T  # (C, r)
        # Shared permission: combine feature-level gate with shared-subspace projection
        # For r < C, test private exceptions strictly in orthogonal complement V_perp!
        if r < C:
            V_perp = Vt_joint[r:].T  # (C, C-r)
            # Project each half's active B onto V_perp and whiten in that (C-r)-dim complement
            # Equivalent: rotate whitened t_a into Sigma^{1/2} V_perp? Simpler & exact:
            # fit orthogonalized response Y_perp = Y @ V_perp on active features!
            _, _, t1_pr_a, _, _, _ = _fit_ridge_half(Z1[:, active], Y1 @ V_perp, lam=lam * 0.5)
            _, _, t2_pr_a, _, _, _ = _fit_ridge_half(Z2[:, active], Y2 @ V_perp, lam=lam * 0.5)
            pi_pr_a, _ = _zero_grounded_gate(t1_pr_a, t2_pr_a, c_fdr=c_fdr_priv, use_neg_symmetry=True)
        else:
            pi_pr_a = np.zeros(n_act, dtype=np.float64)

        V1_r = Vt1[:r].T
        V2_r = Vt2[:r].T
        P1_sh = V1_r @ V1_r.T
        P2_sh = V2_r @ V2_r.T
        P1_pr = np.eye(C) - P1_sh
        P2_pr = np.eye(C) - P2_sh

        ps = pi_feat[active, None]
        pp = pi_pr_a[:, None]
        B1_cand = (B1_a @ P1_sh) * ps + (B1_a @ P1_pr) * pp
        B2_cand = (B2_a @ P2_sh) * ps + (B2_a @ P2_pr) * pp

        err_12 = float(np.mean((Y2_c - Z2_c[:, active] @ B1_cand) ** 2))
        err_21 = float(np.mean((Y1_c - Z1_c[:, active] @ B2_cand) ** 2))
        err = 0.5 * (err_12 + err_21)

        if err < best_err:
            best_err = err
            Pj_sh = V_j @ V_j.T
            Pj_pr = np.eye(C) - Pj_sh
            B_h1 = np.zeros((M, C), dtype=np.float64)
            B_h2 = np.zeros((M, C), dtype=np.float64)
            B_exec = np.zeros((M, C), dtype=np.float64)
            B_h1[active] = (B1_a @ Pj_sh) * ps + (B1_a @ Pj_pr) * pp
            B_h2[active] = (B2_a @ Pj_sh) * ps + (B2_a @ Pj_pr) * pp
            B_exec[active] = 0.5 * (B_h1[active] + B_h2[active])
            pi_pr_full = np.zeros(M, dtype=np.float64)
            pi_pr_full[active] = pi_pr_a
            best_pack = (B_exec, B_h1, B_h2, pi_feat.copy(), pi_pr_full, r)

    B_exec, B_h1, B_h2, pi_sh, pi_pr, best_r = best_pack
    intercept = y_mean - z_mean @ B_exec
    return B_exec, intercept, B_h1, B_h2, pi_sh, pi_pr, best_r


def _seed_from_twin_residual(
    X1: np.ndarray,
    R1: np.ndarray,
    X2: np.ndarray,
    R2: np.ndarray,
    W_active: np.ndarray,
    n_seed: int,
    use_surprise: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Op 3: Full-rank cross-replica surprise-weighted excess input covariance operator.

    Unlike linear cross-covariance X^T R (whose rank is capped by output rank r <= C),
    the excess input covariance on high-residual examples:
        Delta_k = (1 / n_k) * P_perp X_k^T diag(u_k - mean(u_k)) X_k P_perp
    has rank up to d and isolates individual sparse-firing unexplained mechanisms even when
    they share a 1-D or low-rank context subspace.

    Anti-spike & null-safety: an eigenvector v of 0.5*(Delta_1 + Delta_2) is accepted ONLY if
    BOTH replicas independently show excess variance: min(v^T Delta_1 v, v^T Delta_2 v) > cutoff,
    where cutoff is self-calibrated from the negative spectral tail of 0.5*(Delta_1 + Delta_2).
    """
    d = X1.shape[1]
    C = R1.shape[1]
    if n_seed <= 0:
        return np.zeros((d, 0)), np.zeros((0,))

    def excess_cov(X: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw_r2 = np.sum(R * R, axis=1)
        med = float(np.median(raw_r2)) + 1e-8
        r_norm = np.sqrt(raw_r2 + 1e-12)
        r_cap = np.minimum(1.0, (8.0 * np.sqrt(med)) / r_norm)
        R_safe = R * r_cap[:, None]
        Sigma = (R_safe.T @ R_safe) / len(X) + 1e-6 * np.eye(C)
        R_w = R_safe @ _sym_inv_sqrt(Sigma)
        rw2 = np.sum(R_w * R_w, axis=1)
        med_w = float(np.median(rw2)) + 1e-8
        if use_surprise:
            # Emphasize rare high-residual tails while keeping leverage bounded
            u = np.clip(rw2 / med_w, 0.25, 16.0)
        else:
            # Uniform/linear residual norm ablation (no tail amplification)
            u = np.clip(np.sqrt(rw2 / med_w), 0.25, 4.0)
        u_c = u - float(np.mean(u))
        D = (X.T * u_c[None, :]) @ X / len(X)
        return 0.5 * (D + D.T), rw2

    D1, r1_sq = excess_cov(X1, R1)
    D2, r2_sq = excess_cov(X2, R2)

    if W_active.shape[1] > 0:
        Q_act, _ = np.linalg.qr(W_active)
        P_perp = np.eye(d) - Q_act @ Q_act.T
        D1 = P_perp @ D1 @ P_perp
        D2 = P_perp @ D2 @ P_perp

    M_avg = 0.5 * (D1 + D2)
    eigvals, eigvecs = np.linalg.eigh(M_avg)

    # Self-calibrating spectral symmetry bound from negative tail of average excess covariance
    lam_neg = max(0.0, float(-eigvals[0]))
    cutoff = max(0.05, 1.20 * lam_neg)

    chosen = []
    for idx in range(d - 1, -1, -1):
        if eigvals[idx] <= cutoff:
            break
        v = eigvecs[:, idx]
        e1 = float(v @ D1 @ v)
        e2 = float(v @ D2 @ v)
        # Strict twin-replica agreement: BOTH D1 and D2 must independently exceed cutoff!
        # Single-replica spikes have e2 ~ 0 and are rejected identically.
        if min(e1, e2) > cutoff * 0.85:
            chosen.append(v.copy())
            if len(chosen) >= n_seed:
                break

    if not chosen:
        return np.zeros((d, 0)), np.zeros((0,))

    V = np.column_stack(chosen)
    thetas = np.empty(V.shape[1], dtype=np.float64)
    for j in range(V.shape[1]):
        v = V[:, j]
        p1, p2 = X1 @ v, X2 @ v
        pos_e = (
            float(np.mean(r1_sq[p1 > 1.2])) if np.any(p1 > 1.2) else 0.0
        ) + (
            float(np.mean(r2_sq[p2 > 1.2])) if np.any(p2 > 1.2) else 0.0
        )
        neg_e = (
            float(np.mean(r1_sq[p1 < -1.2])) if np.any(p1 < -1.2) else 0.0
        ) + (
            float(np.mean(r2_sq[p2 < -1.2])) if np.any(p2 < -1.2) else 0.0
        )
        if neg_e > pos_e:
            V[:, j] = -v
        thetas[j] = 1.45
    return normalize_cols(V), thetas


def _apply_prior_leash(
    W: np.ndarray,
    W_anchor: np.ndarray,
    is_prior: np.ndarray,
    min_cos: float,
) -> np.ndarray:
    """Keep prior slots within a bounded cosine cone around their anchor."""
    if not np.any(is_prior):
        return W
    W_out = W.copy()
    W_p = W_out[:, is_prior]
    W_a = W_anchor[:, is_prior]
    c_a = np.sum(W_p * W_a, axis=0)
    viol = c_a < min_cos
    if np.any(viol):
        perp = W_p[:, viol] - W_a[:, viol] * c_a[viol][None, :]
        perp = normalize_cols(perp)
        sin_max = np.sqrt(max(0.0, 1.0 - min_cos * min_cos))
        W_p[:, viol] = min_cos * W_a[:, viol] + sin_max * perp
        W_out[:, is_prior] = normalize_cols(W_p)
    return W_out


def _local_replica_adam_varpro(
    X: np.ndarray,
    Y: np.ndarray,
    W_init: np.ndarray,
    th_init: np.ndarray,
    W_anchor: np.ndarray,
    is_prior: np.ndarray,
    n_steps: int,
    lr_w: float,
    lr_th: float,
    lam: float,
    prior_tether: float,
    prior_min_cos: float,
    use_surprise: bool,
    B_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one twin replica locally on its own half (X, Y) with fast VarPro + Adam.

    Key separation: ALL slots (both confirmed and dormant plastic) participate in local
    detector refinement so dormant slots can unmix and align with rare mechanisms, while
    executable prediction gating stays strictly outside in Op 1 + Op 2!
    """
    W = W_init.copy()
    theta = th_init.copy()
    M = W.shape[1]

    Z = softplus_act(X @ W - theta[None, :])
    if B_init is not None and B_init.shape[0] == M and np.any(np.abs(B_init) > 1e-6):
        B = B_init.copy()
        intercept = Y.mean(axis=0) - Z.mean(axis=0) @ B
    else:
        B, intercept, _, _, _, _ = _fit_ridge_half(Z, Y, lam=lam)

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mth, vth = np.zeros_like(theta), np.zeros_like(theta)

    for step in range(1, n_steps + 1):
        if step % 6 == 1 and step > 1:
            Z = softplus_act(X @ W - theta[None, :])
            B, intercept, _, _, _, _ = _fit_ridge_half(Z, Y, lam=lam)

        U = X @ W - theta[None, :]
        Z = softplus_act(U)
        G = softplus_grad(U)
        E = (Z @ B + intercept[None, :]) - Y

        # Robust Winsorization at 8x median error norm (protects against extreme spikes)
        e2 = np.sum(E * E, axis=1)
        med_e = float(np.median(e2)) + 1e-8
        e_cap = np.minimum(1.0, (8.0 * np.sqrt(med_e)) / np.sqrt(e2 + 1e-12))
        E_safe = E * e_cap[:, None]

        # Bounded surprise boost on plastic slots only (prior slots refine on unbiased error)
        if use_surprise and np.any(~is_prior):
            surp = np.clip(e2 / med_e, 0.5, 6.0)
            surp = surp / (float(np.mean(surp)) + 1e-8)
            dU_all = (E_safe @ B.T) * G / len(X)
            dU_surp = ((E_safe * surp[:, None]) @ B.T) * G / len(X)
            dU = np.where(is_prior[None, :], dU_all, dU_surp)
        else:
            dU = (E_safe @ B.T) * G / len(X)

        gW = X.T @ dU
        gth = -np.sum(dU, axis=0)

        # Tangent-space projection on unit sphere
        gW = gW - W * np.sum(W * gW, axis=0, keepdims=True)
        if np.any(is_prior) and prior_tether > 0.0:
            diff = W[:, is_prior] - W_anchor[:, is_prior]
            diff = diff - W[:, is_prior] * np.sum(W[:, is_prior] * diff, axis=0, keepdims=True)
            gW[:, is_prior] += prior_tether * diff

        # Adam updates on W and theta
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * (gW * gW)
        mth = 0.9 * mth + 0.1 * gth
        vth = 0.999 * vth + 0.001 * (gth * gth)

        mW_hat = mW / (1.0 - 0.9 ** step)
        vW_hat = vW / (1.0 - 0.999 ** step)
        mth_hat = mth / (1.0 - 0.9 ** step)
        vth_hat = vth / (1.0 - 0.999 ** step)

        W = normalize_cols(W - lr_w * mW_hat / (np.sqrt(vW_hat) + 1e-8))
        W = _apply_prior_leash(W, W_anchor, is_prior, prior_min_cos)
        theta = np.clip(theta - lr_th * mth_hat / (np.sqrt(vth_hat) + 1e-8), 0.1, 2.5)

    return W, theta, B


def fit_twin_feedback(
    prob: Track1Problem,
    name: str = "twin_full",
    n_cycles: int = 8,
    inner_steps: int = 24,
    lr_w: float = 0.025,
    lr_th: float = 0.025,
    prior_tether: float = 0.005,
    prior_max_angle_cos: float = 0.55,
    lam: float = 4.0,
    use_feedback_seed: bool = True,
    use_surprise: bool = True,
    use_abstraction: bool = True,
    allow_mid_prior_add: bool = True,
) -> FittedModel:
    """Train TwinFeedbackNet: two parallel replicas on disjoint halves (D1, D2) synchronized
    by exact fast shared/private VarPro, zero-grounded cross-replica agreement gating,
    and full-rank cross-replica excess-covariance residual feedback."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(prob.seed + 777)

    n = len(prob.X_train)
    half = n // 2
    X1, Y1 = prob.X_train[:half], prob.Y_train[:half]
    X2, Y2 = prob.X_train[half:], prob.Y_train[half:]

    d = prob.d
    P0 = prob.W_prior_init.shape[1]
    n_pl = prob.n_plastic

    W_pl = normalize_cols(rng.normal(size=(d, n_pl)))
    th_pl = np.full(n_pl, 1.35, dtype=np.float64)

    if P0 > 0:
        W = np.hstack([normalize_cols(prob.W_prior_init.copy()), W_pl])
        theta = np.concatenate([prob.theta_prior_init.copy(), th_pl])
        is_prior = np.array([True] * P0 + [False] * n_pl, dtype=bool)
        W_anchor = W.copy()
    else:
        W = W_pl
        theta = th_pl
        is_prior = np.zeros(n_pl, dtype=bool)
        W_anchor = W.copy()

    M = W.shape[1]
    mid_injected = False
    B_exec = np.zeros((M, prob.n_contexts))
    intercept = np.zeros(prob.n_contexts)
    pi_sh = np.zeros(M)
    pi_pr = np.zeros(M)
    best_r = 1

    # Initial check: if the entire training signal is pure null (e.g. whole-label permutation),
    # check initial readout & residual spectrum cleanly on cycle 0.
    for cycle in range(n_cycles):
        # Seamless mid-training prior addition (anchor-preserving expansion!)
        if allow_mid_prior_add and (not mid_injected) and cycle == n_cycles // 2 and prob.W_prior_late.shape[1] > 0:
            P_late = prob.W_prior_late.shape[1]
            W_late = normalize_cols(prob.W_prior_late.copy())
            th_late = prob.theta_prior_late.copy()
            W = np.hstack([W, W_late])
            theta = np.concatenate([theta, th_late])
            is_prior = np.concatenate([is_prior, np.ones(P_late, dtype=bool)])
            W_anchor = np.hstack([W_anchor, W_late])
            M = W.shape[1]
            mid_injected = True

        # Op 1 + Op 2: Exact fast shared/private readout & zero-grounded cross-replica gate
        Z1 = softplus_act(X1 @ W - theta[None, :])
        Z2 = softplus_act(X2 @ W - theta[None, :])
        B_exec, intercept, B_h1, B_h2, pi_sh, pi_pr, best_r = _select_shared_private_readout(
            Z1, Y1, Z2, Y2, lam=lam, use_abstraction=use_abstraction,
        )
        active_mask = (pi_sh > 0.0) | (pi_pr > 0.0)

        # Reversible consolidation: retire duplicate plastic slots overlapping stronger confirmed features
        if np.any(active_mask):
            cos_mat = np.abs(W.T @ W)
            np.fill_diagonal(cos_mat, 0.0)
            act_idx = np.where(active_mask)[0]
            norms = np.linalg.norm(B_exec[act_idx], axis=1)
            order = act_idx[np.argsort(-norms)]
            kept = []
            for idx in order:
                if (not is_prior[idx]) and any(cos_mat[idx, k] > 0.90 for k in kept):
                    active_mask[idx] = False
                    pi_sh[idx] = 0.0
                    pi_pr[idx] = 0.0
                else:
                    kept.append(idx)

        # Op 3: Top-down confirmed residual feedback -> seed dormant plastic slots via excess covariance
        seeded_any = False
        if use_feedback_seed and cycle < n_cycles - 1:
            dormant_pl = np.where((~is_prior) & (~active_mask))[0]
            if dormant_pl.size > 0:
                R1 = Y1 - (Z1 @ B_h1 + (Y1.mean(axis=0) - Z1.mean(axis=0) @ B_h1)[None, :])
                R2 = Y2 - (Z2 @ B_h2 + (Y2.mean(axis=0) - Z2.mean(axis=0) @ B_h2)[None, :])
                W_act = W[:, active_mask] if np.any(active_mask) else np.zeros((d, 0))
                n_try = min(int(dormant_pl.size), 6)
                V_new, th_new = _seed_from_twin_residual(
                    X1, R1, X2, R2, W_act, n_seed=n_try, use_surprise=use_surprise,
                )
                k_new = V_new.shape[1]
                if k_new > 0:
                    slots = dormant_pl[:k_new]
                    W[:, slots] = V_new
                    theta[slots] = th_new
                    seeded_any = True

        # Early exit on pure null (nothing confirmed AND no replicated residual excess!)
        if (not np.any(active_mask)) and (not seeded_any) and cycle >= 1:
            break

        # Op 4: Run two parallel twin replicas independently on D1 and D2, then synchronize!
        lr_scale = 0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * cycle / max(1, n_cycles - 1)))
        # Only refine active/seeded slots + a few plastic slots when something exists;
        # under pure null (nothing confirmed and nothing seeded), skip blind random drift!
        if np.any(active_mask) or seeded_any or (not use_feedback_seed):
            W1, th1, _ = _local_replica_adam_varpro(
                X1, Y1, W, theta, W_anchor, is_prior,
                n_steps=inner_steps, lr_w=lr_w * lr_scale, lr_th=lr_th * lr_scale,
                lam=lam, prior_tether=prior_tether, prior_min_cos=prior_max_angle_cos,
                use_surprise=use_surprise,
            )
            W2, th2, _ = _local_replica_adam_varpro(
                X2, Y2, W, theta, W_anchor, is_prior,
                n_steps=inner_steps, lr_w=lr_w * lr_scale, lr_th=lr_th * lr_scale,
                lam=lam, prior_tether=prior_tether, prior_min_cos=prior_max_angle_cos,
                use_surprise=use_surprise,
            )

            # Synchronize twin replicas: average where they agree; keep prior anchor if they diverge
            pair_cos = np.sum(W1 * W2, axis=0)
            agree_dir = pair_cos > 0.50
            W_next = W.copy()
            th_next = theta.copy()
            if np.any(agree_dir):
                W_next[:, agree_dir] = normalize_cols(W1[:, agree_dir] + W2[:, agree_dir])
                th_next[agree_dir] = 0.5 * (th1[agree_dir] + th2[agree_dir])
            # Divergent plastic slots did not replicate across D1/D2: reset for fresh seeding next cycle
            div_pl = (~is_prior) & (~agree_dir)
            if np.any(div_pl):
                W_next[:, div_pl] = normalize_cols(rng.normal(size=(d, int(np.sum(div_pl)))))
                th_next[div_pl] = 1.40
            # Divergent prior slots snap back gently toward anchor (never drift into noise)
            div_pr = is_prior & (~agree_dir)
            if np.any(div_pr):
                W_next[:, div_pr] = W_anchor[:, div_pr]
                th_next[div_pr] = theta[div_pr]

            W = _apply_prior_leash(W_next, W_anchor, is_prior, prior_max_angle_cos)
            theta = th_next

    # Final exact readout + zero-grounded confirmation on synchronized detectors
    Z1 = softplus_act(X1 @ W - theta[None, :])
    Z2 = softplus_act(X2 @ W - theta[None, :])
    B_exec, intercept, _, _, pi_sh, pi_pr, best_r = _select_shared_private_readout(
        Z1, Y1, Z2, Y2, lam=lam, use_abstraction=use_abstraction,
    )

    return FittedModel(
        name=name,
        W=W,
        theta=theta,
        B=B_exec,
        intercept=intercept,
        pi_shared=pi_sh,
        pi_priv=pi_pr,
        shared_rank=best_r,
        fit_seconds=time.perf_counter() - t0,
    )


def fit_sgd_baseline(
    prob: Track1Problem,
    use_priors: bool,
    name: str,
    n_steps: int = 240,
    lr: float = 0.025,
    wd: float = 1e-3,
) -> FittedModel:
    """Strong end-to-end Adam baseline with validation early stopping (random or prior-init)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(prob.seed + (201 if use_priors else 101))
    d, C = prob.d, prob.n_contexts
    X_tr, Y_tr = prob.X_train, prob.Y_train
    X_va, Y_va = prob.X_val, prob.Y_val

    if use_priors and prob.W_prior_init.shape[1] > 0:
        W_p = normalize_cols(prob.W_prior_init.copy())
        th_p = prob.theta_prior_init.copy()
        W_pl = normalize_cols(rng.normal(size=(d, prob.n_plastic)))
        th_pl = np.full(prob.n_plastic, 1.2, dtype=np.float64)
        W = np.hstack([W_p, W_pl])
        theta = np.concatenate([th_p, th_pl])
    else:
        M = prob.W_prior_init.shape[1] + prob.n_plastic
        W = normalize_cols(rng.normal(size=(d, M)))
        theta = np.full(M, 1.2, dtype=np.float64)

    M = W.shape[1]
    B = rng.normal(0.0, 0.1, size=(M, C))
    intercept = Y_tr.mean(axis=0).copy()

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mth, vth = np.zeros_like(theta), np.zeros_like(theta)
    mB, vB = np.zeros_like(B), np.zeros_like(B)
    mi, vi = np.zeros_like(intercept), np.zeros_like(intercept)

    best_val = np.inf
    best_state = (W.copy(), theta.copy(), B.copy(), intercept.copy())
    mid_injected = False
    adam_step = 0

    for step in range(1, n_steps + 1):
        # Fair matched mid-training prior injection for sgd_prior_init
        if use_priors and (not mid_injected) and step == (n_steps // 2 + 1) and prob.W_prior_late.shape[1] > 0:
            P_late = prob.W_prior_late.shape[1]
            W_late = normalize_cols(prob.W_prior_late.copy())
            th_late = prob.theta_prior_late.copy()
            B_late = np.zeros((P_late, C), dtype=np.float64)
            W = np.hstack([W, W_late])
            theta = np.concatenate([theta, th_late])
            B = np.vstack([B, B_late])
            mW = np.hstack([mW, np.zeros_like(W_late)])
            vW = np.hstack([vW, np.zeros_like(W_late)])
            mth = np.concatenate([mth, np.zeros(P_late)])
            vth = np.concatenate([vth, np.zeros(P_late)])
            mB = np.vstack([mB, np.zeros((P_late, C))])
            vB = np.vstack([vB, np.zeros((P_late, C))])
            M = W.shape[1]
            mid_injected = True

        adam_step += 1
        lr_t = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / n_steps)))
        U = X_tr @ W - theta[None, :]
        Z = softplus_act(U)
        G = softplus_grad(U)
        pred = Z @ B + intercept[None, :]
        E = (pred - Y_tr) / len(X_tr)

        gB = Z.T @ E + wd * B
        gi = np.sum(E, axis=0)
        dU = (E @ B.T) * G
        gW = X_tr.T @ dU + wd * W
        gth = -np.sum(dU, axis=0)

        for param, grad, m, v in [
            (W, gW, mW, vW),
            (theta, gth, mth, vth),
            (B, gB, mB, vB),
            (intercept, gi, mi, vi),
        ]:
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * (grad * grad)
            m_hat = m / (1.0 - 0.9 ** adam_step)
            v_hat = v / (1.0 - 0.999 ** adam_step)
            param -= lr_t * m_hat / (np.sqrt(v_hat) + 1e-8)

        W[:] = normalize_cols(W)
        theta[:] = np.clip(theta, 0.1, 2.6)

        if step % 8 == 0 or step == n_steps:
            val_pred = softplus_act(X_va @ W - theta[None, :]) @ B + intercept[None, :]
            val_mse = float(np.mean((val_pred - Y_va) ** 2))
            if val_mse < best_val:
                best_val = val_mse
                best_state = (W.copy(), theta.copy(), B.copy(), intercept.copy())

    Wb, thb, Bb, intb = best_state
    return FittedModel(
        name=name,
        W=Wb,
        theta=thb,
        B=Bb,
        intercept=intb,
        pi_shared=np.ones(Wb.shape[1]),
        pi_priv=np.ones(Wb.shape[1]),
        shared_rank=C,
        fit_seconds=time.perf_counter() - t0,
    )


def fit_frozen_prior_rrr(prob: Track1Problem, name: str = "frozen_prior_rrr") -> FittedModel:
    """Frozen prior bank + validation-tuned regularized RRR / ridge (no polishing or discovery)."""
    t0 = time.perf_counter()
    C = prob.n_contexts
    X_tr, Y_tr = prob.X_train, prob.Y_train
    X_va, Y_va = prob.X_val, prob.Y_val

    W_list = [prob.W_prior_init]
    th_list = [prob.theta_prior_init]
    if prob.W_prior_late.shape[1] > 0:
        W_list.append(prob.W_prior_late)
        th_list.append(prob.theta_prior_late)
    W = normalize_cols(np.hstack(W_list)) if sum(w.shape[1] for w in W_list) > 0 else np.zeros((prob.d, 0))
    theta = np.concatenate(th_list) if W.shape[1] > 0 else np.zeros((0,))
    M = W.shape[1]

    if M == 0:
        return FittedModel(
            name=name,
            W=W,
            theta=theta,
            B=np.zeros((0, C)),
            intercept=Y_tr.mean(axis=0).copy(),
            pi_shared=np.zeros(0),
            pi_priv=np.zeros(0),
            shared_rank=0,
            fit_seconds=time.perf_counter() - t0,
        )

    Z_tr = softplus_act(X_tr @ W - theta[None, :])
    Z_va = softplus_act(X_va @ W - theta[None, :])
    best_val = np.inf
    best_B = np.zeros((M, C))
    best_int = Y_tr.mean(axis=0).copy()
    best_r = C

    for lam in (1.0, 4.0, 16.0, 64.0, 256.0):
        B_raw, _, _, _, Z_c, _ = _fit_ridge_half(Z_tr, Y_tr, lam=lam)
        _, _, Vt = np.linalg.svd(Z_c @ B_raw, full_matrices=False)
        for r in range(1, C + 1):
            V_r = Vt[:r].T
            B_r = B_raw @ (V_r @ V_r.T)
            int_r = Y_tr.mean(axis=0) - Z_tr.mean(axis=0) @ B_r
            val_mse = float(np.mean((Z_va @ B_r + int_r[None, :] - Y_va) ** 2))
            if val_mse < best_val:
                best_val = val_mse
                best_B = B_r
                best_int = int_r
                best_r = r

    return FittedModel(
        name=name,
        W=W,
        theta=theta,
        B=best_B,
        intercept=best_int,
        pi_shared=np.ones(M),
        pi_priv=np.zeros(M),
        shared_rank=best_r,
        fit_seconds=time.perf_counter() - t0,
    )


def fit_varpro_single(
    prob: Track1Problem,
    name: str = "varpro_single",
    n_steps: int = 192,
    lr_w: float = 0.025,
    lr_th: float = 0.025,
    lam: float = 4.0,
) -> FittedModel:
    """Strong single-replica Adam+VarPro baseline (matched optimizer & mid-prior addition,
    no twin replicas, no zero-grounded cross-replica gate, no excess-covariance feedback)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(prob.seed + 301)
    d, C = prob.d, prob.n_contexts
    X_tr, Y_tr = prob.X_train, prob.Y_train
    X_va, Y_va = prob.X_val, prob.Y_val

    P0 = prob.W_prior_init.shape[1]
    W_pl = normalize_cols(rng.normal(size=(d, prob.n_plastic)))
    th_pl = np.full(prob.n_plastic, 1.35, dtype=np.float64)
    if P0 > 0:
        W = np.hstack([normalize_cols(prob.W_prior_init.copy()), W_pl])
        theta = np.concatenate([prob.theta_prior_init.copy(), th_pl])
        is_prior = np.array([True] * P0 + [False] * prob.n_plastic, dtype=bool)
    else:
        W = W_pl
        theta = th_pl
        is_prior = np.zeros(prob.n_plastic, dtype=bool)
    W_anchor = W.copy()

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mth, vth = np.zeros_like(theta), np.zeros_like(theta)

    best_val = np.inf
    best_state = None
    mid_injected = False

    Z = softplus_act(X_tr @ W - theta[None, :])
    B, intercept, _, _, _, _ = _fit_ridge_half(Z, Y_tr, lam=lam)

    for step in range(1, n_steps + 1):
        if (not mid_injected) and step == (n_steps // 2 + 1) and prob.W_prior_late.shape[1] > 0:
            P_late = prob.W_prior_late.shape[1]
            W_late = normalize_cols(prob.W_prior_late.copy())
            th_late = prob.theta_prior_late.copy()
            W = np.hstack([W, W_late])
            theta = np.concatenate([theta, th_late])
            is_prior = np.concatenate([is_prior, np.ones(P_late, dtype=bool)])
            W_anchor = np.hstack([W_anchor, W_late])
            mW = np.hstack([mW, np.zeros_like(W_late)])
            vW = np.hstack([vW, np.zeros_like(W_late)])
            mth = np.concatenate([mth, np.zeros(P_late)])
            vth = np.concatenate([vth, np.zeros(P_late)])
            Z = softplus_act(X_tr @ W - theta[None, :])
            B, intercept, _, _, _, _ = _fit_ridge_half(Z, Y_tr, lam=lam)
            mid_injected = True

        if step % 6 == 0:
            Z = softplus_act(X_tr @ W - theta[None, :])
            B, intercept, _, _, _, _ = _fit_ridge_half(Z, Y_tr, lam=lam)

        lr_scale = 0.35 + 0.65 * 0.5 * (1.0 + np.cos(np.pi * step / n_steps))
        U = X_tr @ W - theta[None, :]
        Z = softplus_act(U)
        G = softplus_grad(U)
        E = (Z @ B + intercept[None, :]) - Y_tr
        dU = (E @ B.T) * G / len(X_tr)
        gW = X_tr.T @ dU
        gth = -np.sum(dU, axis=0)

        gW = gW - W * np.sum(W * gW, axis=0, keepdims=True)
        if np.any(is_prior):
            diff = W[:, is_prior] - W_anchor[:, is_prior]
            diff = diff - W[:, is_prior] * np.sum(W[:, is_prior] * diff, axis=0, keepdims=True)
            gW[:, is_prior] += 0.005 * diff

        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * (gW * gW)
        mth = 0.9 * mth + 0.1 * gth
        vth = 0.999 * vth + 0.001 * (gth * gth)
        mW_hat = mW / (1.0 - 0.9 ** step)
        vW_hat = vW / (1.0 - 0.999 ** step)
        mth_hat = mth / (1.0 - 0.9 ** step)
        vth_hat = vth / (1.0 - 0.999 ** step)

        W = normalize_cols(W - (lr_w * lr_scale) * mW_hat / (np.sqrt(vW_hat) + 1e-8))
        W = _apply_prior_leash(W, W_anchor, is_prior, 0.55)
        theta = np.clip(theta - (lr_th * lr_scale) * mth_hat / (np.sqrt(vth_hat) + 1e-8), 0.1, 2.5)

        if step % 16 == 0 or step == n_steps:
            Z_c = softplus_act(X_tr @ W - theta[None, :])
            B_c, int_c, _, _, _, _ = _fit_ridge_half(Z_c, Y_tr, lam=lam)
            val_pred = softplus_act(X_va @ W - theta[None, :]) @ B_c + int_c[None, :]
            val_mse = float(np.mean((val_pred - Y_va) ** 2))
            if val_mse < best_val:
                best_val = val_mse
                best_state = (W.copy(), theta.copy(), B_c.copy(), int_c.copy())

    Wb, thb, Bb, intb = best_state
    return FittedModel(
        name=name,
        W=Wb,
        theta=thb,
        B=Bb,
        intercept=intb,
        pi_shared=np.ones(Wb.shape[1]),
        pi_priv=np.ones(Wb.shape[1]),
        shared_rank=C,
        fit_seconds=time.perf_counter() - t0,
    )


def fit_oracle(prob: Track1Problem, name: str = "oracle") -> FittedModel:
    """Oracle given exact true detectors (W_true, theta_true) + exact twin shared/private readout."""
    t0 = time.perf_counter()
    half = len(prob.X_train) // 2
    Z1 = softplus_act(prob.X_train[:half] @ prob.W_true - prob.theta_true[None, :])
    Z2 = softplus_act(prob.X_train[half:] @ prob.W_true - prob.theta_true[None, :])
    B_exec, intercept, _, _, pi_sh, pi_pr, best_r = _select_shared_private_readout(
        Z1, prob.Y_train[:half], Z2, prob.Y_train[half:], lam=2.0, use_abstraction=True,
    )
    return FittedModel(
        name=name,
        W=prob.W_true.copy(),
        theta=prob.theta_true.copy(),
        B=B_exec,
        intercept=intercept,
        pi_shared=pi_sh,
        pi_priv=pi_pr,
        shared_rank=best_r,
        fit_seconds=time.perf_counter() - t0,
    )
