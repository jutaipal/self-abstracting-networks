"""Dynamical Visionary Self-Abstractor (`visionary_creativity/dynamical_self_abstractor.py`).

Breaks out of static additive/pairwise operator exhaustion (`Stage 1` Decoder/Operator
Exhaustion finding) by equipping `self-abstracting-networks` with a domain-independent
**Non-Additive Dynamical Operator Algebra** competing blindly on ONE shared, apples-to-apples
two-part held-out MDL gate (evaluated over FULL trajectories when time-series are observed,
or endpoints when only endpoints are observed):

  1. `AdditiveLinear`           : y(x, t) = b + w^T [x, t]                (static additive baseline)
  2. `PairwiseQuadratic`        : y(x, t) = quadratic([x, t])             (static pairwise baseline)
  3. `PowerLawInvariant`        : y = c * prod_j (x_j)^{alpha_j}          (scaling / ratios / products)
  4. `ExponentialStoppingODE`   : d(log N)/dt = r(x) * sigma(-(t-tau)/d)  (developmental growth termination)
  5. `SaturatingTippingODE`     : dD/dt = eta(x)*t^a - beta(x)*D/(Km + D) (repair-saturation aging collapse)
  6. `HillBistableSwitchODE`    : du/dt = a1/(1+(v/K)^n)-g*u, symmetric v (discontinuous fate bifurcation)

Uses fast gradient-based optimization (exact analytical / SINDy derivative BFGS + PyTorch
differentiable ODE unrolling) AND includes a **Forbidden-Hole Strong-Inference Active
Perturbation Proposer** (`propose_forbidden_hole_probes`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import PolynomialFeatures
import torch
import torch.nn.functional as F


def mdl_bits_regression(y_true: np.ndarray, y_pred: np.ndarray, k_eff: int, n_train: int) -> dict:
    """Two-part held-out MDL in bits/sample (identical scale to `adversarial_self_abstractor`)."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    mse = float(np.mean((y_t - y_p) ** 2))
    var = max(float(np.var(y_t)), 1e-12)
    r2 = 1.0 - mse / var
    sigma2 = max(mse, 1e-8)
    nll = 0.5 * math.log2(2.0 * math.pi * math.e * sigma2)
    param_bits = 0.5 * float(k_eff) * math.log2(max(n_train, 2)) / float(max(n_train, 1))
    return dict(
        val_mse=round(mse, 6),
        val_r2=round(r2, 4),
        nll_bits=round(nll, 4),
        param_bits=round(param_bits, 4),
        mdl_bits=round(nll + param_bits, 4),
        k_eff=int(k_eff),
    )


# ==============================================================================
# VECTORIZED ODE INTEGRATORS
# ==============================================================================
def integrate_growth_stopping_ode(
    r: np.ndarray,
    tau_stop: np.ndarray,
    delta: float,
    t_grid: np.ndarray,
    log_n0: float = 0.0,
) -> np.ndarray:
    """Exact integral of d(log N)/dt = r / (1 + exp((t - tau_stop)/delta)).
    Returns log10(N(t)) of shape (N, len(t_grid))."""
    d = max(float(delta), 0.05)
    t = t_grid[None, :]
    tau = tau_stop[:, None]
    rr = r[:, None]

    def _softplus(z):
        return np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -40.0, 30.0))))

    int_sig = t - d * (_softplus((t - tau) / d) - _softplus(-tau / d))
    return (log_n0 + rr * int_sig) / math.log(10.0)


def integrate_saturating_aging_ode(
    eta: np.ndarray,
    beta: np.ndarray,
    alpha: float,
    km: float,
    t_max: float = 150.0,
    dt: float = 0.25,
    d_crit: float = 10.0,
    return_traj_times: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Vectorized RK2 integrator for Michaelis-Menten saturating-removal aging catastrophe:
        dD/dt = eta * (t + 0.5)^alpha - beta * D / (Km + D), death at D(t) >= d_crit."""
    N = len(eta)
    D = np.zeros(N, dtype=np.float64)
    lifespan = np.full(N, t_max, dtype=np.float64)
    alive = np.ones(N, dtype=bool)
    km_pos = max(float(km), 0.05)
    alp = float(np.clip(alpha, 0.0, 2.5))

    n_steps = int(round(t_max / dt))
    traj_out = None
    step_map = {}
    if return_traj_times is not None:
        traj_out = np.zeros((N, len(return_traj_times)), dtype=np.float64)
        for j, tt in enumerate(return_traj_times):
            step_map[int(round(tt / dt))] = j

    for step in range(n_steps + 1):
        t = step * dt
        if step in step_map:
            traj_out[:, step_map[step]] = np.minimum(D, d_crit)
        if not np.any(alive):
            if return_traj_times is None:
                break
            D = np.minimum(D, d_crit)
            continue

        k1 = eta * ((t + 0.5) ** alp) - (beta * D) / (km_pos + np.maximum(D, 0.0))
        D_mid = np.maximum(0.0, D + 0.5 * dt * k1)
        k2 = eta * ((t + 0.5 * dt + 0.5) ** alp) - (beta * D_mid) / (km_pos + D_mid)
        D_next = np.maximum(0.0, D + dt * k2)

        newly_dead = alive & (D_next >= d_crit)
        if np.any(newly_dead):
            frac = (d_crit - D[newly_dead]) / np.maximum(D_next[newly_dead] - D[newly_dead], 1e-9)
            lifespan[newly_dead] = t + dt * np.clip(frac, 0.0, 1.0)
            alive[newly_dead] = False
        D = np.where(alive, D_next, d_crit)

    return lifespan, traj_out


def integrate_hill_bistable_ode(
    a1: np.ndarray,
    a2: np.ndarray,
    hill_n: float = 4.0,
    K_half: float = 1.0,
    gamma: float = 1.0,
    u0: float = 0.52,
    v0: float = 0.48,
    t_end: float = 10.0,
    dt: float = 0.1,
) -> np.ndarray:
    """Vectorized mutual-repression cis-regulatory toggle switch returning fate (u-v)/(u+v)."""
    N = len(a1)
    u = np.full(N, u0, dtype=np.float64)
    v = np.full(N, v0, dtype=np.float64)
    n_p = float(np.clip(hill_n, 1.0, 8.0))
    K_p = max(float(K_half), 0.1)
    g_p = max(float(gamma), 0.1)
    for _ in range(int(round(t_end / dt))):
        du = a1 / (1.0 + (np.maximum(v, 0.0) / K_p) ** n_p) - g_p * u
        dv = a2 / (1.0 + (np.maximum(u, 0.0) / K_p) ** n_p) - g_p * v
        u = np.maximum(0.0, u + dt * du)
        v = np.maximum(0.0, v + dt * dv)
    return (u - v) / (u + v + 1e-6)


@dataclass
class DynamicalCandidate:
    name: str
    family: str
    k_eff: int
    predict_fn: Callable[[np.ndarray], np.ndarray]
    params: dict
    val_stats: dict


class DynamicalVisionarySelfAbstractor:
    """Domain-independent non-additive dynamical self-abstractor competing static baselines
    against dynamical ODE operators on ONE shared apples-to-apples held-out two-part MDL gate."""

    def __init__(self, target_is_positive: bool = True, seed: int = 42):
        self.target_is_positive = target_is_positive
        self.seed = seed
        self.candidates: List[DynamicalCandidate] = []
        self.winner: Optional[DynamicalCandidate] = None

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        t_obs: Optional[np.ndarray] = None,
        traj_tr: Optional[np.ndarray] = None,
        traj_va: Optional[np.ndarray] = None,
        mode: str = "endpoint",  # "endpoint" | "growth_traj" | "aging_traj" | "switch"
    ) -> "DynamicalVisionarySelfAbstractor":
        X_tr = np.asarray(X_tr, dtype=np.float64)
        y_tr = np.asarray(y_tr, dtype=np.float64)
        X_va = np.asarray(X_va, dtype=np.float64)
        y_va = np.asarray(y_va, dtype=np.float64)
        N_tr, D = X_tr.shape
        has_traj = (traj_tr is not None and traj_va is not None and t_obs is not None)
        cands: List[DynamicalCandidate] = []

        # Helper to build apples-to-apples (X, t) stacked matrix for static models when trajectories exist!
        def _stack_xt(X, tg):
            T = len(tg)
            Xr = np.repeat(X, T, axis=0)
            tr = np.tile(tg, len(X))[:, None]
            return np.hstack([Xr, tr])

        # --- Candidate 1: Static Additive Linear (evaluated apples-to-apples on traj_va if has_traj!) ---
        if has_traj and mode == "growth_traj":
            reg1 = RidgeCV(alphas=np.logspace(-4, 3, 25)).fit(_stack_xt(X_tr, t_obs), traj_tr.ravel())
            p1_tr_va = reg1.predict(_stack_xt(X_va, t_obs)).reshape(len(X_va), len(t_obs))
            st1 = mdl_bits_regression(traj_va, p1_tr_va, D + 2, N_tr * len(t_obs))
            pred1 = lambda X, m=reg1, te=float(t_obs[-1]): m.predict(np.hstack([X, np.full((len(X), 1), te)]))
        else:
            reg1 = RidgeCV(alphas=np.logspace(-4, 3, 25)).fit(X_tr, y_tr)
            st1 = mdl_bits_regression(y_va, reg1.predict(X_va), D + 1, N_tr)
            pred1 = lambda X, m=reg1: m.predict(X)
        cands.append(DynamicalCandidate("AdditiveLinear", "static_additive", st1["k_eff"], pred1,
                                        {"coef": np.round(reg1.coef_, 4).tolist()}, st1))

        # --- Candidate 2: Static Pairwise Quadratic (evaluated apples-to-apples!) ---
        pf = PolynomialFeatures(degree=2, include_bias=False)
        if has_traj and mode == "growth_traj":
            Xtr2 = pf.fit_transform(_stack_xt(X_tr, t_obs))
            reg2 = RidgeCV(alphas=np.logspace(-4, 3, 25)).fit(Xtr2, traj_tr.ravel())
            p2_tr_va = reg2.predict(pf.transform(_stack_xt(X_va, t_obs))).reshape(len(X_va), len(t_obs))
            st2 = mdl_bits_regression(traj_va, p2_tr_va, Xtr2.shape[1] + 1, N_tr * len(t_obs))
            pred2 = lambda X, p=pf, m=reg2, te=float(t_obs[-1]): m.predict(p.transform(np.hstack([X, np.full((len(X), 1), te)])))
        else:
            Xtr2 = pf.fit_transform(X_tr)
            reg2 = RidgeCV(alphas=np.logspace(-4, 3, 25)).fit(Xtr2, y_tr)
            st2 = mdl_bits_regression(y_va, reg2.predict(pf.transform(X_va)), Xtr2.shape[1] + 1, N_tr)
            pred2 = lambda X, p=pf, m=reg2: m.predict(p.transform(X))
        cands.append(DynamicalCandidate("PairwiseQuadratic", "static_pairwise", st2["k_eff"], pred2,
                                        {"n_terms": int(Xtr2.shape[1])}, st2))

        # --- Candidate 3: Power-Law / Dimensionless Ratio Invariant ---
        if np.all(X_tr > 0) and np.all(X_va > 0) and np.all(y_tr > 0) and np.all(y_va > 0) and not (has_traj and mode == "growth_traj"):
            reg_pl = RidgeCV(alphas=np.logspace(-4, 2, 20)).fit(np.log(X_tr), np.log(y_tr))
            pred_pl = lambda X, m=reg_pl: np.exp(np.clip(m.predict(np.log(np.maximum(X, 1e-6))), -20.0, 25.0))
            st3 = mdl_bits_regression(y_va, pred_pl(X_va), D + 1, N_tr)
            cands.append(DynamicalCandidate("PowerLawInvariant", "scaling_invariant", D + 1, pred_pl,
                                            {"exponents": np.round(reg_pl.coef_, 3).tolist()}, st3))

        # --- Candidate 4: Exponential / Growth-Stopping Dynamical ODE ---
        if np.all(y_tr > 0) and np.all(y_va > 0) and mode in ("growth_traj", "endpoint"):
            ly10_tr = np.log10(np.maximum(y_tr, 1e-6))
            t_end_g = float(t_obs[-1]) if (t_obs is not None and len(t_obs) > 0) else 18.0

            def _eval_growth(theta, X, tg):
                r_vec = np.maximum(0.05, theta[0] + X @ theta[1:1 + D])
                tau_vec = np.maximum(0.1, theta[1 + D] + X @ theta[2 + D:2 + 2 * D])
                delta = math.exp(float(np.clip(theta[2 + 2 * D], -3.0, 2.5)))
                ln0 = float(theta[3 + 2 * D])
                return integrate_growth_stopping_ode(r_vec, tau_vec, delta, tg, log_n0=ln0)

            def _loss_growth(theta):
                if has_traj and mode == "growth_traj":
                    return float(np.mean((_eval_growth(theta, X_tr, t_obs) - traj_tr) ** 2)) + 1e-4 * float(np.sum(theta ** 2))
                return float(np.mean((_eval_growth(theta, X_tr, np.array([t_end_g]))[:, 0] - ly10_tr) ** 2)) + 1e-4 * float(np.sum(theta ** 2))

            best_g, best_gl = None, float("inf")
            rng = np.random.default_rng(self.seed + 11)
            for rst in range(4):
                th0 = np.zeros(2 * D + 4, dtype=np.float64)
                th0[0] = 0.5 + 0.3 * rst; th0[1 + D] = 1.5 + 1.0 * rst
                th0[1:1 + D] = rng.normal(0, 0.25, size=D); th0[2 + D:2 + 2 * D] = rng.normal(0, 0.4, size=D)
                res = minimize(_loss_growth, th0, method="BFGS", options={"maxiter": 160})
                if res.fun < best_gl:
                    best_gl = res.fun; best_g = res.x.copy()

            if has_traj and mode == "growth_traj":
                st_g = mdl_bits_regression(traj_va, _eval_growth(best_g, X_va, t_obs), 2 * D + 4, N_tr * len(t_obs))
                pred_g = lambda X, th=best_g, te=t_end_g: _eval_growth(th, X, np.array([te]))[:, 0]
            else:
                pred_g = lambda X, th=best_g, te=t_end_g: 10.0 ** np.clip(_eval_growth(th, X, np.array([te]))[:, 0], -4.0, 9.0)
                st_g = mdl_bits_regression(y_va, pred_g(X_va), 2 * D + 4, N_tr)
            cands.append(DynamicalCandidate(
                "ExponentialStoppingODE", "dynamical_stopping", 2 * D + 4, pred_g,
                {"r0": round(float(best_g[0]), 3), "tau0": round(float(best_g[1 + D]), 3),
                 "delta": round(math.exp(float(np.clip(best_g[2 + 2 * D], -3.0, 2.5))), 3)}, st_g
            ))

        # --- Candidate 5: Saturating-Removal Tipping-Point Aging ODE (SINDy exact derivative BFGS!) ---
        if np.all(y_tr > 0) and np.all(y_va > 0) and mode == "aging_traj" and has_traj:
            # Linear positive parameterization (extrapolates cleanly without softplus curvature distortion!)
            def _eval_aging(theta, X, rtimes=None):
                eta_v = np.maximum(0.01, theta[0] + X @ theta[1:1 + D])
                beta_v = np.maximum(0.01, theta[1 + D] + X @ theta[2 + D:2 + 2 * D])
                alp = float(np.clip(theta[2 + 2 * D], 0.05, 2.0))
                km = math.exp(float(np.clip(theta[3 + 2 * D], -2.5, 2.5)))
                return integrate_saturating_aging_ode(eta_v, beta_v, alp, km, t_max=150.0, dt=0.25, d_crit=10.0, return_traj_times=rtimes)

            # Fit dD/dt = eta(X)*(t+0.5)^alpha - beta(X)*D/(Km+D) directly via BFGS (0.05s!)
            dD_dt = np.diff(traj_tr, axis=1) / np.diff(t_obs)[None, :]
            D_mid = 0.5 * (traj_tr[:, :-1] + traj_tr[:, 1:])
            t_mid = 0.5 * (t_obs[:-1] + t_obs[1:])[None, :]
            alive_m = (traj_tr[:, 1:] < 9.2) & (traj_tr[:, :-1] < 9.2) & (D_mid > 0.05)

            def _loss_deriv(theta):
                eta_v = np.maximum(0.005, theta[0] + X_tr @ theta[1:1 + D])[:, None]
                beta_v = np.maximum(0.005, theta[1 + D] + X_tr @ theta[2 + D:2 + 2 * D])[:, None]
                alp = float(np.clip(theta[2 + 2 * D], 0.05, 2.0))
                km = math.exp(float(np.clip(theta[3 + 2 * D], -2.5, 2.5)))
                rhs = eta_v * ((t_mid + 0.5) ** alp) - beta_v * D_mid / (km + np.maximum(D_mid, 0.0))
                return float(np.mean((rhs[alive_m] - dD_dt[alive_m]) ** 2)) + 1e-4 * float(np.sum(theta ** 2))

            best_a, best_al = None, float("inf")
            rng_a = np.random.default_rng(self.seed + 23)
            for rst in range(6):
                th0 = np.zeros(2 * D + 4, dtype=np.float64)
                th0[0] = 0.1 + 0.1 * rst; th0[1 + D] = 0.3 + 0.2 * rst
                th0[1:1 + D] = rng_a.uniform(0.0, 0.3, size=D)
                th0[2 + D:2 + 2 * D] = rng_a.uniform(0.0, 0.8, size=D)
                th0[2 + 2 * D] = 0.6 + 0.2 * (rst % 3); th0[3 + 2 * D] = 0.0
                res = minimize(_loss_deriv, th0, method="BFGS", options={"maxiter": 200})
                if res.fun < best_al:
                    best_al = res.fun; best_a = res.x.copy()

            # Light coordinate polish on integrated lifespan MSE (only 25 evals via Nelder-Mead on top of warm start!)
            sub_i = np.arange(min(N_tr, 60))
            def _loss_ls_only(theta):
                ls, _ = _eval_aging(theta, X_tr[sub_i], rtimes=None)
                return float(np.mean((ls - y_tr[sub_i]) ** 2)) + 1e-4 * float(np.sum(theta ** 2))
            res_pol = minimize(_loss_ls_only, best_a, method="Nelder-Mead", options={"maxiter": 80})
            if res_pol.fun < _loss_ls_only(best_a):
                best_a = res_pol.x.copy()

            pred_a = lambda X, th=best_a: _eval_aging(th, X, rtimes=None)[0]
            # Evaluate apples-to-apples on validation lifespan y_va!
            st_a = mdl_bits_regression(y_va, pred_a(X_va), 2 * D + 4, N_tr)
            cands.append(DynamicalCandidate(
                "SaturatingTippingODE", "dynamical_tipping", 2 * D + 4, pred_a,
                {"alpha": round(float(np.clip(best_a[2 + 2 * D], 0.05, 2.0)), 3),
                 "Km": round(math.exp(float(np.clip(best_a[3 + 2 * D], -2.5, 2.5))), 3),
                 "eta_w": np.round(best_a[1:1 + D], 3).tolist(),
                 "beta_w": np.round(best_a[2 + D:2 + 2 * D], 3).tolist()}, st_a
            ))

        # --- Candidate 6: Hill Bistable Mutual-Repression Fate Switch ODE (Fast PyTorch Autograd!) ---
        if mode == "switch":
            torch.manual_seed(self.seed + 37)
            Xt_tr = torch.from_numpy(X_tr.astype(np.float32))
            yt_tr = torch.from_numpy(y_tr.astype(np.float32))
            best_sw_params, best_sw_loss = None, float("inf")

            def _rollout_hill_torch(w1, b1, w2, b2, raw_n, raw_k, Xt):
                a1 = F.relu(Xt @ w1 + b1) + 0.05
                a2 = F.relu(Xt @ w2 + b2) + 0.05
                hn = 1.5 + 5.5 * torch.sigmoid(raw_n)
                Kh = torch.exp(torch.clamp(raw_k, -1.5, 1.5))
                u = torch.full((Xt.shape[0],), 0.52)
                v = torch.full((Xt.shape[0],), 0.48)
                dt = 0.15
                for _ in range(50):
                    du = a1 / (1.0 + (torch.clamp(v, min=1e-4) / Kh) ** hn) - u
                    dv = a2 / (1.0 + (torch.clamp(u, min=1e-4) / Kh) ** hn) - v
                    u = torch.clamp(u + dt * du, min=1e-4)
                    v = torch.clamp(v + dt * dv, min=1e-4)
                return (u - v) / (u + v + 1e-6)

            for rst in range(4):
                torch.manual_seed(self.seed + 101 * rst)
                w1 = torch.randn(D, requires_grad=True)
                b1 = torch.tensor(0.5, requires_grad=True)
                w2 = torch.randn(D, requires_grad=True)
                b2 = torch.tensor(0.5, requires_grad=True)
                raw_n = torch.tensor(0.0, requires_grad=True)
                raw_k = torch.tensor(0.0, requires_grad=True)
                opt = torch.optim.Adam([w1, b1, w2, b2, raw_n, raw_k], lr=0.06)
                for _ in range(110):
                    opt.zero_grad()
                    p = _rollout_hill_torch(w1, b1, w2, b2, raw_n, raw_k, Xt_tr)
                    loss = F.mse_loss(p, yt_tr) + 5e-4 * (w1.pow(2).sum() + w2.pow(2).sum())
                    loss.backward()
                    opt.step()
                lv = float(loss.detach().item())
                if lv < best_sw_loss:
                    best_sw_loss = lv
                    best_sw_params = tuple(t.detach().clone() for t in (w1, b1, w2, b2, raw_n, raw_k))

            def _pred_sw(X, prms=best_sw_params):
                with torch.no_grad():
                    return _rollout_hill_torch(*prms, torch.from_numpy(np.asarray(X, dtype=np.float32))).numpy().astype(np.float64)

            st_sw = mdl_bits_regression(y_va, _pred_sw(X_va), 2 * D + 4, N_tr)
            hn_val = float((1.5 + 5.5 * torch.sigmoid(best_sw_params[4])).item())
            Kh_val = float(torch.exp(torch.clamp(best_sw_params[5], -1.5, 1.5)).item())
            cands.append(DynamicalCandidate(
                "HillBistableSwitchODE", "dynamical_bifurcation", 2 * D + 4, _pred_sw,
                {"hill_n": round(hn_val, 2), "K_half": round(Kh_val, 3)}, st_sw
            ))

        cands.sort(key=lambda c: c.val_stats["mdl_bits"])
        self.candidates = cands
        self.winner = cands[0]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.winner is not None
        return self.winner.predict_fn(np.asarray(X, dtype=np.float64))

    def propose_forbidden_hole_probes(
        self,
        X_tr: np.ndarray,
        cand_pool: np.ndarray,
        n_probes: int = 16,
    ) -> np.ndarray:
        """Visionary Forbidden-Hole Strong-Inference Batch Proposer:
        Targets unoccupied OOD holes outside X_tr where top-2 rival MDL operators diverge maximally!"""
        assert len(self.candidates) >= 2
        c1, c2 = self.candidates[0], self.candidates[1]
        disagree = np.abs(c1.predict_fn(cand_pool) - c2.predict_fn(cand_pool))
        disagree = disagree / (np.std(disagree) + 1e-8)

        mu = X_tr.mean(axis=0); sd = X_tr.std(axis=0) + 1e-8
        Z_tr = (X_tr - mu) / sd
        Z_pl = (cand_pool - mu) / sd
        d_hole = np.min(np.linalg.norm(Z_pl[:, None, :] - Z_tr[None, :, :], axis=2), axis=1)
        d_hole = d_hole / (np.std(d_hole) + 1e-8)

        score = 0.55 * disagree + 0.45 * d_hole
        chosen = []
        avail = np.ones(len(cand_pool), dtype=bool)
        for _ in range(min(n_probes, len(cand_pool))):
            if not chosen:
                idx = int(np.argmax(score))
            else:
                Z_ch = Z_pl[chosen]
                d_self = np.min(np.linalg.norm(Z_pl[:, None, :] - Z_ch[None, :, :], axis=2), axis=1)
                comb = np.where(avail, score + 0.5 * d_self / (np.std(d_self) + 1e-8), -1e9)
                idx = int(np.argmax(comb))
            chosen.append(idx)
            avail[idx] = False
        return cand_pool[chosen]
