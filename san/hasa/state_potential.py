"""WT-Identity-Free State-Potential & Assay-Nuisance Factorization (`san.hasa.state_potential`).

Addresses two core scientific abstraction failures discovered in H-ASA v0.3.x blind audits:

  1. **State-Function vs. Flat Mutation-Row Abstraction (`SymbolicStatePotential`, `NeuralStatePotential`):**
     Instead of regressing on flat transition rows (which allows trees/MLPs to memorize WT-specific
     burial offsets, inducing non-zero self-transition bias and antisymmetry violations), both
     Crystal (symbolic bilinear/quadratic) and Fluid (multi-seed residual MLP) pillars parameterize
     a WT-identity-free per-site state potential `E(c_i, s(i, a))` and predict strictly via
         y_hat(i, A -> B) = E(c_i, s(i, B)) - E(c_i, s(i, A)).
     This guarantees by algebraic construction (to machine precision `0.000000`):
       - Exact zero self-transition bias: `y_hat(i, A -> A) == 0`,
       - Exact antisymmetry: `y_hat(i, A -> B) + y_hat(i, B -> A) == 0`,
       - Exact thermodynamic cycle closure (Hess's Law): `E(C) - E(A) = (E(B) - E(A)) + (E(C) - E(B))`.
     Combined with **All-Pairs Site-Permutation Augmentation** (`build_all_pairs_site_dataset`,
     yielding a strictly 50/50 stabilizing/destabilizing distribution) and **Tobit Censored
     Likelihood** (`tobit_nll_and_grad`, exact Gaussian tail CDF for assay dynamic-range bounds),
     exact physical symmetry is achieved *without* sacrificing accuracy or stabilizing recall.

  2. **Residual Assay-Nuisance Factorization (`discover_residual_artifacts_hypersphere`,
     `NuisanceFactorizedModel`):**
     Separates universal mechanism `f_univ(x_univ)` from assay-specific / surface / proteolysis
     nuisance `g_nuis(x_nuis)` during training via count-space hypersphere residual shrinkage +
     joint alternating factorization, and **drops `g_nuis` cleanly at inference** so assay-specific
     artifacts do not cause negative transfer on out-of-assay benchmarks (e.g. MegaScale -> Domainome).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _lazy_log_ndtr(z: np.ndarray) -> np.ndarray:
    """Lazily import `scipy.special.log_ndtr` so `import san.hasa` stays strictly zero-scipy/zero-torch."""
    from scipy.special import log_ndtr
    return np.asarray(log_ndtr(z), dtype=np.float64)


def _lazy_minimize(*args: Any, **kwargs: Any) -> Any:
    """Lazily import `scipy.optimize.minimize` on first Tobit L-BFGS call."""
    from scipy.optimize import minimize
    return minimize(*args, **kwargs)


def _lazy_torch() -> Tuple[Any, Any, Any]:
    """Lazily import `(torch, nn, F)` only when `NeuralStatePotential` is actually instantiated/fitted."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


# ---------------------------------------------------------------------------
# 1. All-Pairs Site-Permutation Augmentation & Exact Tobit Censored Likelihood
# ---------------------------------------------------------------------------

@dataclass
class AllPairsDataset:
    """Strictly 50/50 symmetric all-pairs site-permutation dataset with exact censoring flips."""

    ctx: np.ndarray
    state_a: np.ndarray
    state_b: np.ndarray
    y: np.ndarray
    censor: np.ndarray  # -1 = left-censored (y* <= y), 0 = uncensored, +1 = right-censored (y* >= y)
    sample_weight: np.ndarray
    is_mutant_pair: np.ndarray  # True for cycle pairs (B_j -> B_k) whose observation noise variance is 2*sigma^2
    n_forward: int
    n_reverse: int
    n_mutant_pairs: int

    @property
    def stabilizing_fraction(self) -> float:
        nz = np.abs(self.y) > 1e-12
        if not np.any(nz):
            return 0.5
        return float(np.mean(self.y[nz] > 0.0))


def infer_tobit_censor_flags(
    y: np.ndarray,
    tobit_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Infer integer Tobit censoring flags `{-1, 0, +1}` from dynamic-range bounds `(lo, hi)`."""
    yv = np.asarray(y, dtype=np.float64).ravel()
    c = np.zeros(len(yv), dtype=np.int8)
    if tobit_bounds is None:
        return c
    lo, hi = tobit_bounds
    if lo is not None:
        c[yv <= float(lo) + eps] = -1
    if hi is not None:
        c[yv >= float(hi) - eps] = 1
    return c


def build_all_pairs_site_dataset(
    site_ids: Sequence[Any],
    ctx: np.ndarray,
    state_a: np.ndarray,
    state_b: np.ndarray,
    y: np.ndarray,
    *,
    censor: Optional[np.ndarray] = None,
    tobit_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    include_reverse: bool = True,
    include_mutant_pairs: bool = True,
    max_mutant_pairs_per_site: int = 24,
    mutant_pair_weight: float = 0.5,
    seed: int = 42,
) -> AllPairsDataset:
    """Construct exact thermodynamic cycle all-pairs augmentation grouped by site.

    For each observed transition `(i, A -> B, y, c)`:
      - Always includes the forward pair `(c_i, s_A, s_B, +y, +c)`.
      - When `include_reverse=True`, includes the exact reverse pair `(c_i, s_B, s_A, -y, -c)`
        (flipping left-censoring into exact right-censoring!).
      - When `include_mutant_pairs=True`, pairs distinct uncensored mutants `(B_j, B_k)` sharing
        site `i` as both `(c_i, s_{B_j}, s_{B_k}, y_k - y_j, 0)` and its exact reverse
        `(c_i, s_{B_k}, s_{B_j}, y_j - y_k, 0)`, teaching the potential `E(i, a)` full relative
        rankings across all states at site `i` while guaranteeing exact 50/50 sign balance.
    """
    C = np.atleast_2d(np.asarray(ctx, dtype=np.float64))
    Sa = np.atleast_2d(np.asarray(state_a, dtype=np.float64))
    Sb = np.atleast_2d(np.asarray(state_b, dtype=np.float64))
    yv = np.asarray(y, dtype=np.float64).ravel()
    n = len(yv)
    if censor is None:
        cv = infer_tobit_censor_flags(yv, tobit_bounds)
    else:
        cv = np.asarray(censor, dtype=np.int8).ravel()

    ctx_parts = [C]
    sa_parts = [Sa]
    sb_parts = [Sb]
    y_parts = [yv]
    c_parts = [cv]
    w_parts = [np.ones(n, dtype=np.float64)]
    mp_parts = [np.zeros(n, dtype=bool)]
    n_rev = 0

    if include_reverse:
        ctx_parts.append(C)
        sa_parts.append(Sb)
        sb_parts.append(Sa)
        y_parts.append(-yv)
        c_parts.append((-cv).astype(np.int8))
        w_parts.append(np.ones(n, dtype=np.float64))
        mp_parts.append(np.zeros(n, dtype=bool))
        n_rev = n

    n_mut_pairs = 0
    if include_mutant_pairs and max_mutant_pairs_per_site != 0 and n >= 2:
        rng = np.random.default_rng(int(seed))
        # Group row indices by site_id
        site_groups: Dict[Any, List[int]] = {}
        for idx, sid in enumerate(site_ids):
            site_groups.setdefault(sid, []).append(idx)

        mp_j: List[int] = []
        mp_k: List[int] = []
        cap = int(max_mutant_pairs_per_site) if max_mutant_pairs_per_site is not None else 10_000_000
        for sid in sorted(site_groups.keys(), key=lambda z: str(z)):
            rows = [r for r in site_groups[sid] if cv[r] == 0]
            m = len(rows)
            if m < 2:
                continue
            total_pairs = m * (m - 1) // 2
            if total_pairs <= cap:
                for a_i in range(m):
                    for b_i in range(a_i + 1, m):
                        mp_j.append(rows[a_i])
                        mp_k.append(rows[b_i])
            else:
                # Deterministic unbiased subsample of unordered pairs at this site
                rows_arr = np.asarray(rows, dtype=np.int64)
                iu, ju = np.triu_indices(m, k=1)
                chosen = rng.choice(len(iu), size=cap, replace=False)
                for ch in chosen:
                    mp_j.append(int(rows_arr[iu[ch]]))
                    mp_k.append(int(rows_arr[ju[ch]]))

        if mp_j:
            j_idx = np.asarray(mp_j, dtype=np.int64)
            k_idx = np.asarray(mp_k, dtype=np.int64)
            dy = yv[k_idx] - yv[j_idx]
            mw = float(max(mutant_pair_weight, 1e-6))
            # Forward mutant-mutant (B_j -> B_k, y_k - y_j)
            ctx_parts.append(C[j_idx])
            sa_parts.append(Sb[j_idx])
            sb_parts.append(Sb[k_idx])
            y_parts.append(dy)
            c_parts.append(np.zeros(len(j_idx), dtype=np.int8))
            w_parts.append(np.full(len(j_idx), mw, dtype=np.float64))
            mp_parts.append(np.ones(len(j_idx), dtype=bool))
            # Exact reverse mutant-mutant (B_k -> B_j, y_j - y_k)
            ctx_parts.append(C[k_idx])
            sa_parts.append(Sb[k_idx])
            sb_parts.append(Sb[j_idx])
            y_parts.append(-dy)
            c_parts.append(np.zeros(len(j_idx), dtype=np.int8))
            w_parts.append(np.full(len(j_idx), mw, dtype=np.float64))
            mp_parts.append(np.ones(len(j_idx), dtype=bool))
            n_mut_pairs = 2 * len(j_idx)

    return AllPairsDataset(
        ctx=np.vstack(ctx_parts),
        state_a=np.vstack(sa_parts),
        state_b=np.vstack(sb_parts),
        y=np.concatenate(y_parts),
        censor=np.concatenate(c_parts),
        sample_weight=np.concatenate(w_parts),
        is_mutant_pair=np.concatenate(mp_parts),
        n_forward=n,
        n_reverse=n_rev,
        n_mutant_pairs=n_mut_pairs,
    )


def _inv_mills_ratio(z: np.ndarray) -> np.ndarray:
    """Numerically stable inverse Mills ratio phi(z) / Phi(z) for all real z (including z << -20)."""
    zv = np.asarray(z, dtype=np.float64)
    out = np.empty_like(zv)
    deep = zv < -25.0
    if np.any(deep):
        zd = zv[deep]
        # Exact asymptotic expansion: phi(z)/Phi(z) = -z - 1/z + 2/z^3 - 10/z^5 ...
        out[deep] = -zd - 1.0 / zd + 2.0 / (zd ** 3) - 10.0 / (zd ** 5)
    if np.any(~deep):
        zn = zv[~deep]
        log_phi = -0.5 * zn * zn - _LOG_SQRT_2PI
        log_Phi = _lazy_log_ndtr(zn)
        out[~deep] = np.exp(log_phi - log_Phi)
    return out


def tobit_nll_and_grad(
    mu: np.ndarray,
    y: np.ndarray,
    censor: np.ndarray,
    sigma: float | np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, float]:
    """Exact Tobit censored Gaussian NLL and analytical gradients w.r.t. `(mu, log_sigma)`.

    Returns `(mean_weighted_nll, d_nll_d_mu, d_nll_d_log_sigma)` where `sigma` is a positive
    scalar (or 1D array of positive scales).
    """
    m = np.asarray(mu, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    cv = np.asarray(censor, dtype=np.int8).ravel()
    sig = np.broadcast_to(np.asarray(sigma, dtype=np.float64), m.shape).copy()
    sig = np.maximum(sig, 1e-4)
    w = np.ones_like(m) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()
    w_sum = max(float(np.sum(w)), 1e-12)

    nll = np.zeros_like(m)
    d_mu = np.zeros_like(m)
    d_log_sig = np.zeros_like(m)

    m0 = cv == 0
    if np.any(m0):
        r0 = (m[m0] - yv[m0]) / sig[m0]
        nll[m0] = np.log(sig[m0]) + _LOG_SQRT_2PI + 0.5 * r0 * r0
        d_mu[m0] = r0 / sig[m0]
        d_log_sig[m0] = 1.0 - r0 * r0

    ml = cv < 0  # left-censored: true y* <= y -> P(Y* <= y) = Phi((y - mu)/sigma)
    if np.any(ml):
        zl = (yv[ml] - m[ml]) / sig[ml]
        imr = _inv_mills_ratio(zl)
        nll[ml] = -_lazy_log_ndtr(zl)
        d_mu[ml] = imr / sig[ml]
        d_log_sig[ml] = imr * zl

    mr = cv > 0  # right-censored: true y* >= y -> P(Y* >= y) = Phi((mu - y)/sigma)
    if np.any(mr):
        zr = (m[mr] - yv[mr]) / sig[mr]
        imr = _inv_mills_ratio(zr)
        nll[mr] = -_lazy_log_ndtr(zr)
        d_mu[mr] = -imr / sig[mr]
        d_log_sig[mr] = imr * zr

    loss = float(np.sum(w * nll) / w_sum)
    grad_mu = (w * d_mu) / w_sum
    grad_log_sig = float(np.sum(w * d_log_sig) / w_sum)
    return loss, grad_mu, grad_log_sig


# ---------------------------------------------------------------------------
# 2. Symbolic Crystal State Potential: E(c_i, s(i, a)) -> ddG = E(B) - E(A)
# ---------------------------------------------------------------------------

class SymbolicStatePotential:
    """WT-identity-free symbolic bilinear + quadratic state potential (Crystal pillar).

    Parameterizes a per-site state energy:
        E_w(c_i, s(i, a)) = w_lin^T s + w_quad^T s_cont^2 + sum_{p,q} W_{pq} c_{i,p} s_q
    and predicts strictly by exact state difference:
        ddG(i, A -> B) = E_w(c_i, s_B) - E_w(c_i, s_A) = theta^T (Phi(c_i, s_B) - Phi(c_i, s_A)).

    Guarantees exact `0.000000` self-transition bias, exact `0.000000` antisymmetry, and exact
    Hess's Law thermodynamic cycle closure by algebraic construction. Supports all-pairs site
    augmentation, exact convex Tobit censored likelihood (L-BFGS-B), and symmetric heteroscedastic
    uncertainty calibration (`sigma(A -> B) == sigma(B -> A)`).
    """

    def __init__(
        self,
        *,
        ridge_alpha: float = 10.0,
        include_interactions: bool = True,
        include_quadratic: bool = True,
        max_ctx_for_interactions: int = 16,
        tobit_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
        all_pairs: bool = True,
        max_mutant_pairs_per_site: int = 24,
        mutant_pair_weight: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.include_interactions = bool(include_interactions)
        self.include_quadratic = bool(include_quadratic)
        self.max_ctx_for_interactions = int(max(0, max_ctx_for_interactions))
        self.tobit_bounds = tobit_bounds
        self.all_pairs = bool(all_pairs)
        self.max_mutant_pairs_per_site = int(max_mutant_pairs_per_site)
        self.mutant_pair_weight = float(mutant_pair_weight)
        self.seed = int(seed)

        self.ctx_mean_: Optional[np.ndarray] = None
        self.ctx_std_: Optional[np.ndarray] = None
        self.state_mean_: Optional[np.ndarray] = None
        self.state_std_: Optional[np.ndarray] = None
        self.nonbinary_state_cols_: np.ndarray = np.zeros(0, dtype=np.int64)
        self.inter_ctx_cols_: np.ndarray = np.zeros(0, dtype=np.int64)
        self.theta_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.sigma_hom_: float = 1.0
        self.basis_names_: List[str] = []
        self._sigma_weights_: Optional[np.ndarray] = None
        self._sigma_cal_: float = 1.0
        self._sigma_floor_: float = 1e-3
        self._sigma_bounds_: Tuple[float, float] = (-10.0, 4.0)
        self.training_summary_: Dict[str, Any] = {}

    def _fit_scalers(self, ctx: np.ndarray, state_a: np.ndarray, state_b: np.ndarray) -> None:
        self.ctx_mean_ = np.mean(ctx, axis=0)
        self.ctx_std_ = np.maximum(np.std(ctx, axis=0), 1e-6)
        # Pool both A and B states so standardization is 100% symmetric between A and B!
        S_both = np.vstack([state_a, state_b])
        self.state_mean_ = np.mean(S_both, axis=0)
        self.state_std_ = np.maximum(np.std(S_both, axis=0), 1e-6)
        # Identify non-binary continuous state columns for quadratic energy terms
        nonbin = []
        for j in range(S_both.shape[1]):
            u = np.unique(np.round(S_both[:, j], 6))
            if len(u) > 2:
                nonbin.append(j)
        self.nonbinary_state_cols_ = np.asarray(nonbin, dtype=np.int64)
        n_ic = min(ctx.shape[1], self.max_ctx_for_interactions)
        self.inter_ctx_cols_ = np.arange(n_ic, dtype=np.int64)

    def _state_phi(self, ctx: np.ndarray, state: np.ndarray) -> np.ndarray:
        assert self.ctx_mean_ is not None and self.state_mean_ is not None
        C_z = np.clip((ctx - self.ctx_mean_[None, :]) / self.ctx_std_[None, :], -6.0, 6.0)
        S_z = np.clip((state - self.state_mean_[None, :]) / self.state_std_[None, :], -6.0, 6.0)
        blocks = [S_z]
        if self.include_quadratic and len(self.nonbinary_state_cols_) > 0:
            S_nb = S_z[:, self.nonbinary_state_cols_]
            blocks.append(S_nb ** 2)
            blocks.append(np.tanh(0.5 * S_nb))
        if self.include_interactions and len(self.inter_ctx_cols_) > 0:
            # Vectorized bilinear outer product: c_p * s_q -> (N, n_ic * d_s)
            C_sub = C_z[:, self.inter_ctx_cols_]
            inter = (C_sub[:, :, None] * S_z[:, None, :]).reshape(len(ctx), -1)
            blocks.append(inter)
        return np.hstack(blocks)

    def _build_basis_names(
        self,
        d_c: int,
        d_s: int,
        ctx_names: Optional[Sequence[str]] = None,
        state_names: Optional[Sequence[str]] = None,
    ) -> List[str]:
        cn = list(ctx_names) if ctx_names is not None else [f"c{j}" for j in range(d_c)]
        sn = list(state_names) if state_names is not None else [f"s{j}" for j in range(d_s)]
        names = [f"d({sn[j]})" for j in range(d_s)]
        if self.include_quadratic:
            for j in self.nonbinary_state_cols_:
                names.append(f"d({sn[int(j)]}^2)")
            for j in self.nonbinary_state_cols_:
                names.append(f"d(tanh(0.5*{sn[int(j)]}))")
        if self.include_interactions:
            for ci in self.inter_ctx_cols_:
                for q in range(d_s):
                    names.append(f"{cn[int(ci)]}*d({sn[q]})")
        return names

    def delta_phi(self, ctx: np.ndarray, state_a: np.ndarray, state_b: np.ndarray) -> np.ndarray:
        """Exact antisymmetric state-difference design matrix `Phi(c, s_B) - Phi(c, s_A)`."""
        return self._state_phi(ctx, state_b) - self._state_phi(ctx, state_a)

    def fit(
        self,
        ctx: np.ndarray,
        state_a: np.ndarray,
        state_b: np.ndarray,
        y: np.ndarray,
        *,
        site_ids: Optional[Sequence[Any]] = None,
        censor: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
        ctx_names: Optional[Sequence[str]] = None,
        state_names: Optional[Sequence[str]] = None,
    ) -> "SymbolicStatePotential":
        C = np.atleast_2d(np.asarray(ctx, dtype=np.float64))
        Sa = np.atleast_2d(np.asarray(state_a, dtype=np.float64))
        Sb = np.atleast_2d(np.asarray(state_b, dtype=np.float64))
        yv = np.asarray(y, dtype=np.float64).ravel()

        self._fit_scalers(C, Sa, Sb)
        self.basis_names_ = self._build_basis_names(C.shape[1], Sa.shape[1], ctx_names, state_names)

        if self.all_pairs:
            sids = site_ids if site_ids is not None else np.arange(len(yv))
            ds = build_all_pairs_site_dataset(
                sids,
                C,
                Sa,
                Sb,
                yv,
                censor=censor,
                tobit_bounds=self.tobit_bounds,
                include_reverse=True,
                include_mutant_pairs=(site_ids is not None),
                max_mutant_pairs_per_site=self.max_mutant_pairs_per_site,
                mutant_pair_weight=self.mutant_pair_weight,
                seed=self.seed,
            )
            C_fit, Sa_fit, Sb_fit, y_fit, c_fit, w_fit = (
                ds.ctx, ds.state_a, ds.state_b, ds.y, ds.censor, ds.sample_weight
            )
            aug_info = {
                "n_forward": ds.n_forward,
                "n_reverse": ds.n_reverse,
                "n_mutant_pairs": ds.n_mutant_pairs,
                "stabilizing_fraction": round(ds.stabilizing_fraction, 4),
            }
        else:
            C_fit, Sa_fit, Sb_fit, y_fit = C, Sa, Sb, yv
            c_fit = infer_tobit_censor_flags(yv, self.tobit_bounds) if censor is None else np.asarray(censor, dtype=np.int8).ravel()
            w_fit = np.ones(len(yv), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()
            aug_info = {"n_forward": len(yv), "n_reverse": 0, "n_mutant_pairs": 0}

        D = self.delta_phi(C_fit, Sa_fit, Sb_fit)
        p = D.shape[1]
        w_norm = w_fit / max(float(np.mean(w_fit)), 1e-12)

        # Closed-form weighted ridge solution (exact global optimum under Gaussian L2, warm-start for Tobit!)
        Dw = D * w_norm[:, None]
        G = Dw.T @ D + float(self.ridge_alpha) * np.eye(p, dtype=np.float64)
        theta_ridge = np.linalg.solve(G, Dw.T @ y_fit)
        resid_r = y_fit - D @ theta_ridge
        sig0 = max(float(np.sqrt(np.mean(resid_r ** 2))), 0.05)

        has_censoring = bool(np.any(c_fit != 0))
        if not has_censoring:
            self.theta_ = theta_ridge.astype(np.float64)
            self.sigma_hom_ = sig0
            tobit_used = False
        else:
            # Strictly convex Tobit L-BFGS-B jointly optimizing (theta, log_sigma)
            # Scale L2 penalty consistently with mean NLL: (alpha / (2 * N_eff * sig0^2)) * ||theta||^2
            n_eff = float(np.sum(w_fit))
            l2_coef = float(self.ridge_alpha) / max(n_eff * (sig0 ** 2), 1.0)
            x0 = np.concatenate([theta_ridge, np.array([math.log(sig0)], dtype=np.float64)])

            def _obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
                th = params[:-1]
                lsig = float(np.clip(params[-1], -4.0, 3.0))
                sig_val = math.exp(lsig)
                mu = D @ th
                nll_val, g_mu, g_lsig = tobit_nll_and_grad(mu, y_fit, c_fit, sig_val, sample_weight=w_fit)
                reg_val = 0.5 * l2_coef * float(np.dot(th, th))
                g_th = (D.T @ g_mu) + l2_coef * th
                return nll_val + reg_val, np.concatenate([g_th, np.array([g_lsig], dtype=np.float64)])

            res = _lazy_minimize(_obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": 120, "ftol": 1e-7})
            self.theta_ = res.x[:-1].astype(np.float64)
            self.sigma_hom_ = float(math.exp(float(np.clip(res.x[-1], -4.0, 3.0))))
            tobit_used = True

        self.training_summary_ = {
            "n_basis": int(p),
            "tobit_used": tobit_used,
            "n_censored": int(np.sum(c_fit != 0)),
            "sigma_hom": round(float(self.sigma_hom_), 5),
            **aug_info,
        }
        return self

    def predict_state_energy(self, ctx: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Evaluate scalar per-site state potential `E(c_i, s(i, a))`."""
        return self._state_phi(ctx, state) @ self.theta_

    def predict(self, ctx: np.ndarray, state_a: np.ndarray, state_b: np.ndarray) -> np.ndarray:
        """Predict strictly antisymmetric transition effect `E(c_i, s_B) - E(c_i, s_A)`."""
        return self.delta_phi(ctx, state_a, state_b) @ self.theta_

    def _sym_uncertainty_features(self, ctx: np.ndarray, state_a: np.ndarray, state_b: np.ndarray) -> np.ndarray:
        """Strictly A <-> B symmetric feature vector for heteroscedastic variance modeling."""
        assert self.ctx_mean_ is not None and self.state_mean_ is not None
        C_z = np.clip((ctx - self.ctx_mean_[None, :]) / self.ctx_std_[None, :], -6.0, 6.0)
        Sa_z = np.clip((state_a - self.state_mean_[None, :]) / self.state_std_[None, :], -6.0, 6.0)
        Sb_z = np.clip((state_b - self.state_mean_[None, :]) / self.state_std_[None, :], -6.0, 6.0)
        # Symmetric invariants: C_z, |Sb - Sa|, |pred|
        abs_ds = np.abs(Sb_z - Sa_z)
        abs_pred = np.abs(self.predict(ctx, state_a, state_b))[:, None]
        return np.hstack([np.ones((len(ctx), 1), dtype=np.float64), C_z, abs_ds, abs_pred])

    def fit_symmetric_sigma(
        self,
        ctx_screen: np.ndarray,
        state_a_screen: np.ndarray,
        state_b_screen: np.ndarray,
        y_screen: np.ndarray,
        *,
        ridge_alpha: float = 50.0,
    ) -> "SymbolicStatePotential":
        """Fit a strictly A <-> B symmetric NLL-calibrated heteroscedastic sigma on `val_screen`."""
        y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
        p_sc = self.predict(ctx_screen, state_a_screen, state_b_screen)
        sq_err = (y_sc - p_sc) ** 2
        base_var = max(float(np.mean(sq_err)), 1e-6)
        self._sigma_floor_ = max(0.05 * float(np.std(y_sc - p_sc)), 1e-3)

        Phi_u = self._sym_uncertainty_features(ctx_screen, state_a_screen, state_b_screen)
        target = np.log(np.maximum(sq_err, 0.05 * base_var))
        reg = float(ridge_alpha) * np.eye(Phi_u.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        w_u = np.linalg.solve(Phi_u.T @ Phi_u + reg, Phi_u.T @ target)

        lo_lv = float(math.log(self._sigma_floor_ ** 2))
        hi_lv = float(math.log(max(25.0 * base_var, 1.0)))
        self._sigma_bounds_ = (lo_lv, hi_lv)
        raw_var_sc = np.exp(np.clip(Phi_u @ w_u, lo_lv, hi_lv))
        self._sigma_weights_ = w_u
        self._sigma_cal_ = float(np.sqrt(np.clip(float(np.mean(sq_err / np.maximum(raw_var_sc, 1e-8))), 0.25, 9.0)))
        return self

    def predict_sigma(self, ctx: np.ndarray, state_a: np.ndarray, state_b: np.ndarray) -> np.ndarray:
        """Predict symmetric heteroscedastic standard deviation `sigma(A -> B) == sigma(B -> A)`."""
        if self._sigma_weights_ is None:
            return np.full(len(ctx), max(self.sigma_hom_, 1e-3), dtype=np.float64)
        Phi_u = self._sym_uncertainty_features(ctx, state_a, state_b)
        lo_lv, hi_lv = self._sigma_bounds_
        lv = np.clip(Phi_u @ self._sigma_weights_, lo_lv, hi_lv)
        return np.maximum(self._sigma_cal_ * np.sqrt(np.exp(lv)), self._sigma_floor_)

    def top_symbolic_laws(self, top_k: int = 12) -> List[Dict[str, Any]]:
        """Return the top-k highest-magnitude Crystal state-potential interaction laws."""
        if self.theta_.size == 0:
            return []
        order = np.argsort(np.abs(self.theta_))[::-1][: int(top_k)]
        out = []
        for idx in order:
            nm = self.basis_names_[int(idx)] if int(idx) < len(self.basis_names_) else f"phi_{int(idx)}"
            out.append({"term": nm, "weight": round(float(self.theta_[int(idx)]), 5)})
        return out


# ---------------------------------------------------------------------------
# 3. Neural Fluid State Potential Ensemble (PyTorch GPU/CPU, Exact Antisymmetry + Tobit + LTV)
# ---------------------------------------------------------------------------

def _build_state_potential_net(d_ctx: int, d_state: int, hidden_dim: int = 128, dropout: float = 0.1) -> Any:
    """Lazily construct the PyTorch residual state potential network without eager `import torch`."""
    torch, nn, F = _lazy_torch()

    class _StatePotentialNet(nn.Module):
        """WT-identity-free residual neural state potential E_theta(c_i, s(i, a)) + symmetric log-var head."""

        def __init__(self) -> None:
            super().__init__()
            d_in = d_ctx + d_state
            self.in_proj = nn.Sequential(
                nn.Linear(d_in, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.res_block1 = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.res_block2 = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.head = nn.Linear(hidden_dim, 1)
            self.energy_lin = nn.Linear(d_state, 1, bias=False)
            self.logvar_net = nn.Sequential(
                nn.Linear(d_ctx + 2 * d_state + 1, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.SiLU(),
                nn.Linear(hidden_dim // 4, 1),
            )

        def state_energy(self, c: Any, s: Any) -> Any:
            h = self.in_proj(torch.cat([c, s], dim=-1))
            h = F.silu(h + self.res_block1(h))
            h = F.silu(h + self.res_block2(h))
            return (self.head(h) + self.energy_lin(s)).squeeze(-1)

        def forward(self, c: Any, sa: Any, sb: Any) -> Tuple[Any, Any]:
            mu = self.state_energy(c, sb) - self.state_energy(c, sa)
            abs_mu = torch.abs(mu.detach()).unsqueeze(-1)
            u_in = torch.cat([c, torch.abs(sb - sa), 0.5 * (sa + sb), abs_mu], dim=-1)
            log_var = torch.clamp(self.logvar_net(u_in).squeeze(-1), min=-5.0, max=3.5)
            return mu, log_var

    return _StatePotentialNet()


def _tobit_heteroscedastic_nll_torch(
    mu: Any,
    log_var: Any,
    y: Any,
    censor: Any,
    sample_weight: Any,
    is_mutant_pair: Optional[Any] = None,
) -> Any:
    torch, _, _ = _lazy_torch()
    # Mutant-mutant cycle pairs (y_k - y_j) carry exact 2*sigma^2 observation variance!
    eff_lv = log_var + (math.log(2.0) * is_mutant_pair.float() if is_mutant_pair is not None else 0.0)
    sigma = torch.exp(0.5 * eff_lv).clamp(min=1e-3)
    nll_unc = 0.5 * eff_lv + 0.5 * ((y - mu) / sigma) ** 2 + _LOG_SQRT_2PI
    z_left = (y - mu) / sigma
    nll_left = -torch.special.log_ndtr(z_left)
    z_right = (mu - y) / sigma
    nll_right = -torch.special.log_ndtr(z_right)
    nll = torch.where(censor < 0, nll_left, torch.where(censor > 0, nll_right, nll_unc))
    return torch.sum(sample_weight * nll) / torch.clamp(torch.sum(sample_weight), min=1e-8)


class NeuralStatePotential:
    """Multi-seed neural WT-identity-free state potential ensemble with Law-of-Total-Variance sigma.

    Guarantees exact `0.000000` self-mutation bias and `0.000000` antisymmetry across every seed
    and for the full ensemble, trained with all-pairs site-permutation augmentation + exact
    heteroscedastic Tobit censored NLL.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        n_seeds: int = 3,
        epochs: int = 25,
        batch_size: int = 2048,
        lr: float = 2e-3,
        weight_decay: float = 1e-3,
        dropout: float = 0.1,
        tobit_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
        all_pairs: bool = True,
        max_mutant_pairs_per_site: int = 24,
        mutant_pair_weight: float = 0.5,
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.n_seeds = int(max(1, n_seeds))
        self.epochs = int(max(1, epochs))
        self.batch_size = int(max(32, batch_size))
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.dropout = float(dropout)
        self.tobit_bounds = tobit_bounds
        self.all_pairs = bool(all_pairs)
        self.max_mutant_pairs_per_site = int(max_mutant_pairs_per_site)
        self.mutant_pair_weight = float(mutant_pair_weight)
        self.seed = int(seed)
        self._device_arg = device
        self.device = str(device) if device is not None else "auto"

        self.ctx_mean_: Optional[np.ndarray] = None
        self.ctx_std_: Optional[np.ndarray] = None
        self.state_mean_: Optional[np.ndarray] = None
        self.state_std_: Optional[np.ndarray] = None
        self.models_: List[Any] = []
        self.sigma_cal_: float = 1.0
        self.sigma_floor_: float = 1e-3
        self.training_summary_: Dict[str, Any] = {}

    def _standardize(
        self, ctx: np.ndarray, state_a: np.ndarray, state_b: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.ctx_mean_ is not None and self.state_mean_ is not None
        C_z = np.clip((ctx - self.ctx_mean_[None, :]) / self.ctx_std_[None, :], -6.0, 6.0).astype(np.float32)
        Sa_z = np.clip((state_a - self.state_mean_[None, :]) / self.state_std_[None, :], -6.0, 6.0).astype(np.float32)
        Sb_z = np.clip((state_b - self.state_mean_[None, :]) / self.state_std_[None, :], -6.0, 6.0).astype(np.float32)
        return C_z, Sa_z, Sb_z

    def fit(
        self,
        ctx: np.ndarray,
        state_a: np.ndarray,
        state_b: np.ndarray,
        y: np.ndarray,
        *,
        site_ids: Optional[Sequence[Any]] = None,
        censor: Optional[np.ndarray] = None,
        val_screen: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> "NeuralStatePotential":
        torch, _, _ = _lazy_torch()
        if self._device_arg is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(self._device_arg)

        C = np.atleast_2d(np.asarray(ctx, dtype=np.float64))
        Sa = np.atleast_2d(np.asarray(state_a, dtype=np.float64))
        Sb = np.atleast_2d(np.asarray(state_b, dtype=np.float64))
        yv = np.asarray(y, dtype=np.float64).ravel()

        self.ctx_mean_ = np.mean(C, axis=0)
        self.ctx_std_ = np.maximum(np.std(C, axis=0), 1e-6)
        S_both = np.vstack([Sa, Sb])
        self.state_mean_ = np.mean(S_both, axis=0)
        self.state_std_ = np.maximum(np.std(S_both, axis=0), 1e-6)

        if self.all_pairs:
            sids = site_ids if site_ids is not None else np.arange(len(yv))
            ds = build_all_pairs_site_dataset(
                sids,
                C,
                Sa,
                Sb,
                yv,
                censor=censor,
                tobit_bounds=self.tobit_bounds,
                include_reverse=True,
                include_mutant_pairs=(site_ids is not None),
                max_mutant_pairs_per_site=self.max_mutant_pairs_per_site,
                mutant_pair_weight=self.mutant_pair_weight,
                seed=self.seed,
            )
            C_fit, Sa_fit, Sb_fit, y_fit, c_fit, w_fit, mp_fit = (
                ds.ctx, ds.state_a, ds.state_b, ds.y, ds.censor, ds.sample_weight, ds.is_mutant_pair
            )
        else:
            C_fit, Sa_fit, Sb_fit, y_fit = C, Sa, Sb, yv
            c_fit = infer_tobit_censor_flags(yv, self.tobit_bounds) if censor is None else np.asarray(censor, dtype=np.int8).ravel()
            w_fit = np.ones(len(yv), dtype=np.float64)
            mp_fit = np.zeros(len(yv), dtype=bool)

        Cz, Saz, Sbz = self._standardize(C_fit, Sa_fit, Sb_fit)
        dev = torch.device(self.device)
        t_C = torch.from_numpy(Cz).to(dev)
        t_Sa = torch.from_numpy(Saz).to(dev)
        t_Sb = torch.from_numpy(Sbz).to(dev)
        t_y = torch.from_numpy(y_fit.astype(np.float32)).to(dev)
        t_c = torch.from_numpy(c_fit.astype(np.int8)).to(dev)
        t_w = torch.from_numpy(w_fit.astype(np.float32)).to(dev)
        t_mp = torch.from_numpy(mp_fit).to(dev)

        val_tensors = None
        if val_screen is not None:
            vC, vSa, vSb, vy = val_screen
            vCz, vSaz, vSbz = self._standardize(
                np.atleast_2d(np.asarray(vC, dtype=np.float64)),
                np.atleast_2d(np.asarray(vSa, dtype=np.float64)),
                np.atleast_2d(np.asarray(vSb, dtype=np.float64)),
            )
            val_tensors = (
                torch.from_numpy(vCz).to(dev),
                torch.from_numpy(vSaz).to(dev),
                torch.from_numpy(vSbz).to(dev),
                torch.from_numpy(np.asarray(vy, dtype=np.float32).ravel()).to(dev),
            )

        self.models_ = []
        n_rows = len(y_fit)
        d_ctx, d_state = Cz.shape[1], Saz.shape[1]

        for s_idx in range(self.n_seeds):
            seed_s = self.seed + 101 * s_idx
            torch.manual_seed(seed_s)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed_s)
            net = _build_state_potential_net(d_ctx, d_state, hidden_dim=self.hidden_dim, dropout=self.dropout).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

            best_val = float("inf")
            best_state = None
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed_s)

            for ep in range(self.epochs):
                net.train()
                perm = torch.randperm(n_rows, generator=gen, device=dev)
                for start in range(0, n_rows, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    opt.zero_grad(set_to_none=True)
                    mu_b, lv_b = net(t_C[idx], t_Sa[idx], t_Sb[idx])
                    loss = _tobit_heteroscedastic_nll_torch(mu_b, lv_b, t_y[idx], t_c[idx], t_w[idx], t_mp[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

                if val_tensors is not None:
                    net.eval()
                    with torch.no_grad():
                        vmu, vlv = net(val_tensors[0], val_tensors[1], val_tensors[2])
                        vsig = torch.exp(0.5 * vlv).clamp(min=1e-3)
                        vnll = float(torch.mean(0.5 * vlv + 0.5 * ((val_tensors[3] - vmu) / vsig) ** 2).item())
                    if vnll < best_val:
                        best_val = vnll
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()
            self.models_.append(net)

        # Calibrate ensemble Law-of-Total-Variance sigma strictly on val_screen if supplied
        if val_screen is not None:
            vC, vSa, vSb, vy = val_screen
            vy_arr = np.asarray(vy, dtype=np.float64).ravel()
            mu_sc, raw_sig_sc = self._predict_raw(vC, vSa, vSb)
            self.sigma_floor_ = max(0.05 * float(np.std(vy_arr - mu_sc)), 1e-3)
            ratio = float(np.mean(((vy_arr - mu_sc) ** 2) / np.maximum(raw_sig_sc ** 2, self.sigma_floor_ ** 2)))
            self.sigma_cal_ = float(np.sqrt(np.clip(ratio, 0.25, 9.0)))
        else:
            self.sigma_cal_ = 1.0
            self.sigma_floor_ = 1e-3

        self.training_summary_ = {
            "n_seeds": self.n_seeds,
            "n_train_rows": int(n_rows),
            "n_censored": int(np.sum(c_fit != 0)),
            "device": self.device,
            "sigma_cal": round(float(self.sigma_cal_), 4),
        }
        return self

    def _predict_raw(
        self, ctx: np.ndarray, state_a: np.ndarray, state_b: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        torch, _, _ = _lazy_torch()
        C = np.atleast_2d(np.asarray(ctx, dtype=np.float64))
        Sa = np.atleast_2d(np.asarray(state_a, dtype=np.float64))
        Sb = np.atleast_2d(np.asarray(state_b, dtype=np.float64))
        Cz, Saz, Sbz = self._standardize(C, Sa, Sb)
        dev = torch.device(self.device)
        n = len(C)

        mus = np.zeros((len(self.models_), n), dtype=np.float64)
        vars_ = np.zeros((len(self.models_), n), dtype=np.float64)
        bs = max(self.batch_size * 2, 4096)

        with torch.no_grad():
            for m_i, net in enumerate(self.models_):
                net.eval()
                for st in range(0, n, bs):
                    en = min(n, st + bs)
                    tc = torch.from_numpy(Cz[st:en]).to(dev)
                    tsa = torch.from_numpy(Saz[st:en]).to(dev)
                    tsb = torch.from_numpy(Sbz[st:en]).to(dev)
                    mu_b, lv_b = net(tc, tsa, tsb)
                    mus[m_i, st:en] = mu_b.detach().cpu().numpy().astype(np.float64)
                    vars_[m_i, st:en] = torch.exp(lv_b).detach().cpu().numpy().astype(np.float64)

        mu_ens = np.mean(mus, axis=0)
        # Exact Law of Total Variance across seeds
        aleat = np.mean(vars_, axis=0)
        epist = np.mean((mus - mu_ens[None, :]) ** 2, axis=0)
        raw_sig = np.sqrt(np.maximum(aleat + epist, 1e-8))
        return mu_ens, raw_sig

    def predict(self, ctx: np.ndarray, state_a: np.ndarray, state_b: np.ndarray) -> np.ndarray:
        mu, _ = self._predict_raw(ctx, state_a, state_b)
        return mu

    def predict_with_sigma(
        self, ctx: np.ndarray, state_a: np.ndarray, state_b: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        mu, raw_sig = self._predict_raw(ctx, state_a, state_b)
        sig = np.maximum(self.sigma_cal_ * raw_sig, self.sigma_floor_)
        return mu, sig


# ---------------------------------------------------------------------------
# 4. Residual Assay-Nuisance Discovery (Count-Space Hypersphere) & Factorization
# ---------------------------------------------------------------------------

@dataclass
class ResidualArtifactReport:
    """Summary of residual hypersphere assay-artifact discovery."""

    n_samples: int
    n_nuisance_features: int
    raw_residual_var: float
    artifact_var_explained: float
    artifact_r2: float
    hypersphere_radius: float
    raw_coef_norm: float
    shrunk_coef_norm: float
    shrinkage_factor: float
    n_active_count_buckets: int
    top_nuisance_directions: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_nuisance_features": self.n_nuisance_features,
            "raw_residual_var": round(self.raw_residual_var, 6),
            "artifact_var_explained": round(self.artifact_var_explained, 6),
            "artifact_r2": round(self.artifact_r2, 5),
            "hypersphere_radius": round(self.hypersphere_radius, 5),
            "raw_coef_norm": round(self.raw_coef_norm, 5),
            "shrunk_coef_norm": round(self.shrunk_coef_norm, 5),
            "shrinkage_factor": round(self.shrinkage_factor, 5),
            "n_active_count_buckets": self.n_active_count_buckets,
            "top_nuisance_directions": list(self.top_nuisance_directions),
        }


def discover_residual_artifacts_hypersphere(
    residuals: np.ndarray,
    X_nuis: np.ndarray,
    *,
    count_buckets: Optional[Sequence[Any]] = None,
    nuis_names: Optional[Sequence[str]] = None,
    ridge_alpha: float = 10.0,
    sphere_gamma: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, ResidualArtifactReport]:
    """Count-space & feature-space hypersphere residual artifact discovery.

    Computes the residual projection onto candidate assay/surface/proteolysis nuisance features
    `X_nuis` (and optional discrete count-space buckets `count_buckets`, e.g. `(surface_bin, aa)`),
    then applies **James–Stein / hypersphere soft-thresholding**:
        w_shrunk = max(0, 1 - tau_sphere / (||w_std||_2 + 1e-12)) * w_std
    where `tau_sphere = sphere_gamma * sqrt(d_nuis * sigma_r^2 / N)` is the expected null noise
    hypersphere radius. Pure noise residuals inside the hypersphere shrink identically to `0.0`
    (GIGO-safe), while systematic assay artifacts outside the hypersphere are cleanly isolated.

    Returns `(artifact_pred, w_shrunk_on_standardized_X_nuis, ResidualArtifactReport)`.
    """
    r = np.asarray(residuals, dtype=np.float64).ravel()
    Xn = np.atleast_2d(np.asarray(X_nuis, dtype=np.float64))
    n, d = Xn.shape
    r_c = r - float(np.mean(r))
    raw_var = max(float(np.var(r_c)), 1e-12)

    mu_x = np.mean(Xn, axis=0)
    sd_x = np.maximum(np.std(Xn, axis=0), 1e-6)
    Z = np.clip((Xn - mu_x[None, :]) / sd_x[None, :], -6.0, 6.0)

    # Ridge projection in standardized nuisance space
    G = Z.T @ Z + float(ridge_alpha) * np.eye(d, dtype=np.float64)
    w_raw = np.linalg.solve(G, Z.T @ r_c)
    raw_norm = float(np.linalg.norm(w_raw))

    # Expected null hypersphere radius in standardized coefficient space
    tau_sphere = float(sphere_gamma) * math.sqrt(float(d) * raw_var / max(float(n), 1.0))
    shrink = max(0.0, 1.0 - tau_sphere / max(raw_norm, 1e-12))
    w_shrunk = shrink * w_raw
    pred_art = Z @ w_shrunk

    # Optional count-space bucket hypersphere subtraction (shrinks per-bucket residual means
    # against their exact count-dependent noise shell `sphere_gamma * sqrt(sigma^2 / n_bucket)`)
    n_active_buckets = 0
    if count_buckets is not None:
        r_rem = r_c - pred_art
        rem_std = math.sqrt(max(float(np.var(r_rem)), 1e-12))
        buckets = np.asarray(list(count_buckets))
        uniq_b = np.unique(buckets)
        bucket_shift = np.zeros(n, dtype=np.float64)
        for b in uniq_b:
            mb = buckets == b
            nb = int(np.sum(mb))
            if nb < 3:
                continue
            mean_b = float(np.mean(r_rem[mb]))
            rad_b = float(sphere_gamma) * rem_std / math.sqrt(float(nb))
            sh_b = max(0.0, 1.0 - rad_b / max(abs(mean_b), 1e-12))
            if sh_b > 0.0:
                n_active_buckets += 1
                bucket_shift[mb] = sh_b * mean_b
        pred_art = pred_art + bucket_shift

    art_var = float(np.var(pred_art))
    art_r2 = float(max(0.0, 1.0 - float(np.mean((r_c - pred_art) ** 2)) / raw_var))
    names = list(nuis_names) if nuis_names is not None else [f"nuis_{j}" for j in range(d)]
    top_idx = np.argsort(np.abs(w_shrunk))[::-1][: min(8, d)]
    top_dirs = [
        {"feature": names[int(j)], "shrunk_weight": round(float(w_shrunk[int(j)]), 5)}
        for j in top_idx
        if abs(float(w_shrunk[int(j)])) > 1e-6
    ]

    rep = ResidualArtifactReport(
        n_samples=int(n),
        n_nuisance_features=int(d),
        raw_residual_var=raw_var,
        artifact_var_explained=art_var,
        artifact_r2=art_r2,
        hypersphere_radius=tau_sphere,
        raw_coef_norm=raw_norm,
        shrunk_coef_norm=float(np.linalg.norm(w_shrunk)),
        shrinkage_factor=shrink,
        n_active_count_buckets=n_active_buckets,
        top_nuisance_directions=top_dirs,
    )
    return pred_art, w_shrunk, rep


class NuisanceFactorizedModel:
    """Joint Universal + Training-Only Assay/Surface-Nuisance Factorization Model.

    Decomposes training targets into a universal physical/evolutionary predictor `f_univ(x_univ)`
    plus a training-only assay/surface-nuisance head `g_nuis(x_nuis)`:
        y_train = f_univ(x_univ) + g_nuis(x_nuis) + eps

    Why joint factorization matters:
      - Fitting `f_univ` alone on `y_train` forces `f_univ` to absorb protease cleavage sites
        (e.g. surface K/R for trypsin, surface F/W/Y for chymotrypsin) and N/C-terminal surface
        degrons, causing severe negative transfer on out-of-assay benchmarks (e.g. Domainome 1.0).
      - Jointly solving `(f_univ, g_nuis)` with hypersphere noise-shell shrinkage on `g_nuis`
        isolates assay-specific artifacts inside `g_nuis` during training, then **drops `g_nuis`
        cleanly at inference (`predict_universal`)** so only universal folding physics transfers!

    Supports both:
      - Direct linear/ridge universal basis (`X_univ`, optionally zero-intercept antisymmetric),
      - Wrapping ANY `SymbolicStatePotential` or `NeuralStatePotential` as `f_univ` via alternating
        hypersphere-denoised nuisance peeling!
    """

    def __init__(
        self,
        *,
        univ_ridge_alpha: float = 10.0,
        nuis_ridge_alpha: float = 25.0,
        sphere_gamma: float = 2.0,
        fit_intercept: bool = False,
        n_alt_iters: int = 4,
        orthogonalize_collinear_nuisance: bool = True,
        max_collinearity_r2: float = 0.75,
    ) -> None:
        self.univ_ridge_alpha = float(univ_ridge_alpha)
        self.nuis_ridge_alpha = float(nuis_ridge_alpha)
        self.sphere_gamma = float(sphere_gamma)
        self.fit_intercept = bool(fit_intercept)
        self.n_alt_iters = int(max(1, n_alt_iters))
        self.orthogonalize_collinear_nuisance = bool(orthogonalize_collinear_nuisance)
        self.max_collinearity_r2 = float(np.clip(max_collinearity_r2, 0.05, 0.999))

        self.w_univ_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.b_univ_: float = 0.0
        self.w_nuis_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.b_nuis_: float = 0.0
        self.nuis_mean_: Optional[np.ndarray] = None
        self.nuis_std_: Optional[np.ndarray] = None
        self.nuis_shrink_: float = 0.0
        self.artifact_report_: Optional[ResidualArtifactReport] = None
        self.collinearity_report_: Optional[Dict[str, Any]] = None
        self._wrapped_state_model: Optional[Any] = None

    def _guard_nuisance_collinearity(
        self,
        U_basis: np.ndarray,
        Zn: np.ndarray,
        nuis_names: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Detect and orthogonalize nuisance columns collinear with `U_basis` (signal-theft guard).

        Measures per-column `R^2(Z_nuis_j ~ U_basis)` on training rows. Any nuisance feature with
        `R^2 > max_collinearity_r2` is flagged as overlapping the universal representation; when
        `orthogonalize_collinear_nuisance=True`, those columns are projected onto the orthogonal
        complement of `U_basis` (or zeroed if `R^2 > 0.995`) so `g_nuis` cannot steal universal
        signal and collapse out-of-assay transfer!
        """
        n, dn = Zn.shape
        names = list(nuis_names) if nuis_names is not None else [f"nuis_{j}" for j in range(dn)]
        U = np.atleast_2d(np.asarray(U_basis, dtype=np.float64))
        du = U.shape[1]
        if n < 10 or du == 0 or dn == 0:
            return Zn.copy(), {
                "max_r2": 0.0,
                "mean_r2": 0.0,
                "flagged_collinear_features": [],
                "orthogonalized_features": [],
                "nuisance_signal_theft_warning": False,
                "per_feature_r2": {names[j]: 0.0 for j in range(dn)},
            }

        # Deterministic subsample for O(ms) Gram solve on large datasets (>20k rows)
        if n > 20_000:
            s_idx = np.linspace(0, n - 1, 20_000, dtype=np.int64)
            U_fit, Z_fit = U[s_idx], Zn[s_idx]
        else:
            U_fit, Z_fit = U, Zn

        u_mu = np.mean(U_fit, axis=0)
        u_sd = np.maximum(np.std(U_fit, axis=0), 1e-6)
        Uz_fit = np.clip((U_fit - u_mu[None, :]) / u_sd[None, :], -6.0, 6.0)
        Uz_all = np.clip((U - u_mu[None, :]) / u_sd[None, :], -6.0, 6.0)

        # Solve (Uz^T Uz + lam I) B = Uz^T Z_fit for all dn columns in one BLAS call
        G = Uz_fit.T @ Uz_fit + 1e-2 * np.eye(du, dtype=np.float64)
        try:
            B = np.linalg.solve(G, Uz_fit.T @ Z_fit)
        except np.linalg.LinAlgError:
            B = np.linalg.lstsq(G, Uz_fit.T @ Z_fit, rcond=None)[0]
        Z_hat = Uz_all @ B

        Zn_eff = Zn.copy()
        r2_by_name: Dict[str, float] = {}
        flagged: List[str] = []
        ortho_done: List[str] = []
        r2_vals: List[float] = []

        for j in range(dn):
            zj = Zn[:, j]
            var_j = float(np.var(zj))
            if var_j <= 1e-12:
                r2_j = 0.0
            else:
                res_j = zj - Z_hat[:, j]
                r2_j = float(np.clip(1.0 - float(np.var(res_j)) / var_j, 0.0, 1.0))
            r2_by_name[names[j]] = round(r2_j, 4)
            r2_vals.append(r2_j)
            if r2_j > self.max_collinearity_r2:
                flagged.append(names[j])
                if self.orthogonalize_collinear_nuisance:
                    ortho_done.append(names[j])
                    if r2_j >= 0.995:
                        Zn_eff[:, j] = 0.0
                    else:
                        Zn_eff[:, j] = zj - Z_hat[:, j]

        report = {
            "max_r2": round(float(max(r2_vals)) if r2_vals else 0.0, 4),
            "mean_r2": round(float(np.mean(r2_vals)) if r2_vals else 0.0, 4),
            "max_collinearity_r2_threshold": round(self.max_collinearity_r2, 4),
            "flagged_collinear_features": flagged,
            "orthogonalized_features": ortho_done,
            "nuisance_signal_theft_warning": bool(len(flagged) > 0),
            "per_feature_r2": r2_by_name,
        }
        return Zn_eff, report

    def fit(
        self,
        X_univ: np.ndarray,
        X_nuis: np.ndarray,
        y: np.ndarray,
        *,
        count_buckets: Optional[Sequence[Any]] = None,
        nuis_names: Optional[Sequence[str]] = None,
        sample_weight: Optional[np.ndarray] = None,
        assay_contrast_target: Optional[np.ndarray] = None,
    ) -> "NuisanceFactorizedModel":
        """Jointly factorize `y = f_univ(X_univ) + g_nuis(X_nuis)` with hypersphere shrinkage.

        If `assay_contrast_target` (e.g. `deltaG_trypsin - deltaG_chymotrypsin` on training rows)
        is supplied, `g_nuis` also aligns with the measured within-training protease contrast!
        """
        Xu = np.atleast_2d(np.asarray(X_univ, dtype=np.float64))
        Xn = np.atleast_2d(np.asarray(X_nuis, dtype=np.float64))
        yv = np.asarray(y, dtype=np.float64).ravel()
        n, du = Xu.shape
        dn = Xn.shape[1]
        w_s = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()
        w_s = w_s / max(float(np.mean(w_s)), 1e-12)

        self.nuis_mean_ = np.mean(Xn, axis=0)
        self.nuis_std_ = np.maximum(np.std(Xn, axis=0), 1e-6)
        Zn_raw = np.clip((Xn - self.nuis_mean_[None, :]) / self.nuis_std_[None, :], -6.0, 6.0)
        Zn, col_rep = self._guard_nuisance_collinearity(Xu, Zn_raw, nuis_names=nuis_names)
        self.collinearity_report_ = col_rep

        # Build joint block design [Xu, (1), Zn, (1_nuis)] and solve exact joint penalized ridge!
        if self.fit_intercept:
            Au = np.column_stack([Xu, np.ones(n, dtype=np.float64)])
            pen_u = np.concatenate([np.full(du, self.univ_ridge_alpha), np.array([0.0])])
        else:
            Au = Xu
            pen_u = np.full(du, self.univ_ridge_alpha)

        An = np.column_stack([Zn, np.ones(n, dtype=np.float64)])
        pen_n = np.concatenate([np.full(dn, self.nuis_ridge_alpha), np.array([1e-3])])

        A_joint = np.hstack([Au, An])
        Aw = A_joint * w_s[:, None]
        reg = np.diag(np.concatenate([pen_u, pen_n]))
        beta = np.linalg.solve(Aw.T @ A_joint + reg, Aw.T @ yv)

        p_u = Au.shape[1]
        beta_u = beta[:p_u]
        beta_n = beta[p_u:]
        w_nuis_raw = beta_n[:dn]
        b_nuis_raw = float(beta_n[dn])

        # Apply hypersphere residual noise-shell verification on the nuisance head so pure-noise
        # nuisance columns shrink to exact zero (GIGO-safe!) while true assay confounds are kept.
        pred_u_init = Au @ beta_u
        r_for_art = yv - pred_u_init
        _, _, rep = discover_residual_artifacts_hypersphere(
            r_for_art,
            Zn,
            count_buckets=count_buckets,
            nuis_names=nuis_names,
            ridge_alpha=self.nuis_ridge_alpha,
            sphere_gamma=self.sphere_gamma,
        )
        # If an auxiliary assay contrast target is supplied (e.g. deltaG_t - deltaG_c), also check
        # whether X_nuis explains that measured assay contrast cleanly outside the noise shell!
        shrink = float(rep.shrinkage_factor)
        if assay_contrast_target is not None:
            ac = np.asarray(assay_contrast_target, dtype=np.float64).ravel()
            valid_ac = np.isfinite(ac)
            if int(np.sum(valid_ac)) >= 20:
                _, _, rep_ac = discover_residual_artifacts_hypersphere(
                    ac[valid_ac], Zn[valid_ac], ridge_alpha=self.nuis_ridge_alpha, sphere_gamma=self.sphere_gamma
                )
                shrink = max(shrink, float(rep_ac.shrinkage_factor))

        self.nuis_shrink_ = shrink
        self.w_nuis_ = shrink * w_nuis_raw
        self.b_nuis_ = shrink * b_nuis_raw
        self.artifact_report_ = rep

        # Final clean refit of f_univ on nuisance-subtracted target `y_clean = y - g_nuis(X_nuis)`
        g_nuis_tr = Zn @ self.w_nuis_ + self.b_nuis_
        y_clean = yv - g_nuis_tr
        Auw = Au * w_s[:, None]
        beta_u_final = np.linalg.solve(Auw.T @ Au + np.diag(pen_u), Auw.T @ y_clean)
        if self.fit_intercept:
            self.w_univ_ = beta_u_final[:-1].astype(np.float64)
            self.b_univ_ = float(beta_u_final[-1])
        else:
            self.w_univ_ = beta_u_final.astype(np.float64)
            self.b_univ_ = 0.0
        self._wrapped_state_model = None
        return self

    def fit_with_state_potential(
        self,
        state_model: SymbolicStatePotential,
        ctx: np.ndarray,
        state_a: np.ndarray,
        state_b: np.ndarray,
        X_nuis: np.ndarray,
        y: np.ndarray,
        *,
        site_ids: Optional[Sequence[Any]] = None,
        count_buckets: Optional[Sequence[Any]] = None,
        nuis_names: Optional[Sequence[str]] = None,
    ) -> "NuisanceFactorizedModel":
        """Jointly factorize a `SymbolicStatePotential` (exact 0.000 antisymmetry) + training-only nuisance head!

        Guards against collinear universal-signal theft by projecting nuisance columns with
        `R^2 > max_collinearity_r2` orthogonal to `state_model.delta_phi(ctx, state_a, state_b)`
        and enforcing `eff_nuis_alpha >= state_model.ridge_alpha`.
        """
        Xn = np.atleast_2d(np.asarray(X_nuis, dtype=np.float64))
        yv = np.asarray(y, dtype=np.float64).ravel()
        self.nuis_mean_ = np.mean(Xn, axis=0)
        self.nuis_std_ = np.maximum(np.std(Xn, axis=0), 1e-6)
        Zn_raw = np.clip((Xn - self.nuis_mean_[None, :]) / self.nuis_std_[None, :], -6.0, 6.0)

        # Fit scalers once to inspect exact state-potential basis collinearity against X_nuis
        C_arr = np.atleast_2d(np.asarray(ctx, dtype=np.float64))
        Sa_arr = np.atleast_2d(np.asarray(state_a, dtype=np.float64))
        Sb_arr = np.atleast_2d(np.asarray(state_b, dtype=np.float64))
        state_model._fit_scalers(C_arr, Sa_arr, Sb_arr)
        D_univ = state_model.delta_phi(C_arr, Sa_arr, Sb_arr)
        Zn, col_rep = self._guard_nuisance_collinearity(D_univ, Zn_raw, nuis_names=nuis_names)
        self.collinearity_report_ = col_rep

        eff_nuis_alpha = max(float(self.nuis_ridge_alpha), float(state_model.ridge_alpha))
        g_hat = np.zeros_like(yv)
        w_n = np.zeros(Xn.shape[1], dtype=np.float64)
        b_n = 0.0
        last_rep: Optional[ResidualArtifactReport] = None

        for _ in range(self.n_alt_iters):
            state_model.fit(C_arr, Sa_arr, Sb_arr, yv - g_hat, site_ids=site_ids)
            f_hat = state_model.predict(C_arr, Sa_arr, Sb_arr)
            resid = yv - f_hat
            b_r = float(np.mean(resid))
            _, w_shrunk, rep = discover_residual_artifacts_hypersphere(
                resid,
                Zn,
                count_buckets=count_buckets,
                nuis_names=nuis_names,
                ridge_alpha=eff_nuis_alpha,
                sphere_gamma=self.sphere_gamma,
            )
            w_n = w_shrunk
            b_n = rep.shrinkage_factor * b_r
            g_hat = Zn @ w_n + b_n
            last_rep = rep

        # Final clean universal state-potential fit on nuisance-removed target
        state_model.fit(C_arr, Sa_arr, Sb_arr, yv - g_hat, site_ids=site_ids)
        self._wrapped_state_model = state_model
        self.w_nuis_ = w_n
        self.b_nuis_ = b_n
        self.nuis_shrink_ = 0.0 if last_rep is None else float(last_rep.shrinkage_factor)
        self.artifact_report_ = last_rep
        return self

    def predict_universal(
        self,
        X_univ: Optional[np.ndarray] = None,
        *,
        ctx: Optional[np.ndarray] = None,
        state_a: Optional[np.ndarray] = None,
        state_b: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Inference-time prediction with the training-only nuisance head cleanly DROPPED."""
        if self._wrapped_state_model is not None:
            assert ctx is not None and state_a is not None and state_b is not None
            return self._wrapped_state_model.predict(ctx, state_a, state_b)
        assert X_univ is not None
        Xu = np.atleast_2d(np.asarray(X_univ, dtype=np.float64))
        return self.b_univ_ + Xu @ self.w_univ_

    def predict_nuisance(self, X_nuis: np.ndarray) -> np.ndarray:
        """Evaluate the isolated training-only assay/surface nuisance component `g_nuis`."""
        assert self.nuis_mean_ is not None and self.nuis_std_ is not None
        Xn = np.atleast_2d(np.asarray(X_nuis, dtype=np.float64))
        Zn = np.clip((Xn - self.nuis_mean_[None, :]) / self.nuis_std_[None, :], -6.0, 6.0)
        return self.b_nuis_ + Zn @ self.w_nuis_

    def predict_with_nuisance(
        self,
        X_nuis: np.ndarray,
        X_univ: Optional[np.ndarray] = None,
        *,
        ctx: Optional[np.ndarray] = None,
        state_a: Optional[np.ndarray] = None,
        state_b: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Same-assay diagnostic prediction `f_univ + g_nuis` (never used for OOD assay transfer)."""
        return self.predict_universal(X_univ, ctx=ctx, state_a=state_a, state_b=state_b) + self.predict_nuisance(X_nuis)
