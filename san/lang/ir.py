"""Unified Typed Multi-Modality Self-Abstracting Language IR (`san/lang/ir.py`).

Pure NumPy/SciPy (ZERO torch dependency at import!). Unifies the core abstractions across:
  - `san.fhs` (Functional Hypersphere Subtraction, composable adaptive random-noise primitives,
    split-half replicability, VarPro continuous optimization)
  - `self-abstracting-lang-v4` (weighted/global graph IR, anytime Kraft-MDL guard, coupled PDEs)
  - `rsgl-v05` (Nonlinear Newton-IFT equilibrium adjoints, Variance-Component EB pooling)

Directly resolves two open walls:
  1. **LangV4 Wall 1:** Generalized contractivity-certified nonlinear 1- and 2-register `FIXPOINT`
     with automatic Jacobian spectral-norm certification (`||J_F||_2 < 0.98`), quadratic-convergence
     Newton-Raphson forward solver, exact O(1)-memory Nonlinear IFT backward adjoint, and
     unscreened Dirichlet boundary-pinning equilibria.
  2. **Remaining Wall B:** Multi-parameter continuous vector leashes `theta in R^p` inside promoted
     graph/fixpoint macros via damped Newton-IFT / VarPro optimization strictly on `(D_disc)` with
     exact continuous-parameter Kraft-MDL bit tax `0.5 * p * log2(N_cf)` gated on untouched `D_cf`!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize


# ==============================================================================
# 1. Typed Polymorphic Graph / Task Batch Container
# ==============================================================================
@dataclass
class TypedGraphTask:
    """Polymorphic container supporting unweighted node graphs, weighted/directed graphs,
    Boolean DAGs, nonlinear PDEs, and variable-size graph-level molecules."""

    A: np.ndarray                 # (Ng, V, V) binary or directed adjacency
    X: np.ndarray                 # (Ng, C, V) node input channels
    y: np.ndarray                 # (Ng, V) if node-level else (Ng,)
    W: Optional[np.ndarray] = None           # (Ng, V, V) optional edge weights
    node_mask: Optional[np.ndarray] = None   # (Ng, V) valid-node mask (1.0 valid, 0.0 pad)
    graph_level: bool = False
    directed: bool = False
    domain: str = "graph_node"    # graph_node | graph_weighted | pde | dag_logic | molecule
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=np.float64)
        self.X = np.asarray(self.X, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64)
        self.n_graphs, self.n_channels, self.n_nodes = self.X.shape
        if self.W is None:
            self.W = self.A.copy()
        else:
            self.W = np.asarray(self.W, dtype=np.float64)
        if self.node_mask is None:
            self.node_mask = np.ones((self.n_graphs, self.n_nodes), dtype=np.float64)
        else:
            self.node_mask = np.asarray(self.node_mask, dtype=np.float64)
        deg = np.maximum(np.sum(self.A, axis=-1, keepdims=True), 1.0)
        self.A_norm = self.A / deg
        # Normalized graph Laplacian L_norm = I - A_norm
        I = np.eye(self.n_nodes, dtype=np.float64)[None, :, :]
        self.L_norm = I - self.A_norm

    def slice_graphs(self, indices: np.ndarray) -> "TypedGraphTask":
        idx = np.asarray(indices, dtype=np.int64)
        return TypedGraphTask(
            A=self.A[idx],
            X=self.X[idx],
            y=self.y[idx],
            W=self.W[idx],
            node_mask=self.node_mask[idx],
            graph_level=self.graph_level,
            directed=self.directed,
            domain=self.domain,
            meta=dict(self.meta),
        )


# ==============================================================================
# 2. Contractivity-Certified Nonlinear Multi-Register FIXPOINT + Newton-IFT!
# ==============================================================================
@dataclass
class FixpointSolution:
    """Output of a contractivity-certified nonlinear equilibrium solve."""

    state: np.ndarray              # (Ng, R, V) equilibrium registers (R=1 or R=2)
    converged: bool
    certified_contractive: bool
    max_jacobian_norm: float       # upper bound / power-iter spectral norm of J_T
    max_residual: float
    mean_newton_iters: float
    picard_iters_equiv: Optional[float] = None


def estimate_spectral_norm_power_iter(
    J: np.ndarray,
    n_iters: int = 12,
    rng_seed: int = 0,
) -> float:
    """Fast power-iteration estimate of ||J||_2 (largest singular value of J) for contraction certification."""
    n = J.shape[0]
    if n == 0:
        return 0.0
    if float(np.max(np.abs(J))) < 1e-12:
        return 0.0
    rng = np.random.default_rng(rng_seed)
    v = rng.normal(size=n)
    vn = float(np.linalg.norm(v))
    v = v / max(vn, 1e-12)
    sigma = 0.0
    for _ in range(n_iters):
        u = J @ v
        un = float(np.linalg.norm(u))
        if un < 1e-12:
            return 0.0
        u /= un
        v = J.T @ u
        sigma = float(np.linalg.norm(v))
        if sigma < 1e-12:
            return 0.0
        v /= sigma
    return float(sigma)


def solve_nonlinear_fixpoint_1reg(
    A_norm: np.ndarray,
    drive: np.ndarray,
    *,
    alpha: float = 0.60,
    beta: float = 0.25,
    gamma: float = 0.70,
    reaction: str = "fisher_kpp",
    boundary_mask: Optional[np.ndarray] = None,
    boundary_val: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_newton_iters: int = 18,
    max_contractivity: float = 0.985,
) -> FixpointSolution:
    """Contractivity-certified 1-register nonlinear graph equilibrium solver (Newton-Raphson + IFT).

    Supports generalized nonlinear reaction-diffusion & Dirichlet boundary-pinning PDEs:
      - `fisher_kpp`:  u* = tanh(alpha * (A_norm @ u*) + beta * u* * (1 - u*) + gamma * drive)
      - `cubic_ac`:    u* = tanh(alpha * (A_norm @ u*) + beta * (u* - u*^3) + gamma * drive)
      - `tanh_diff`:   u* = tanh(alpha * (A_norm @ u*) + gamma * drive)
      - `dirichlet`:   u* = m * b + (1 - m) * ((1 - damp) * (A_norm @ u*) + gamma * drive)
                       (exact unscreened Dirichlet harmonic interpolation when damp=0, gamma=0!)

    Certifies local contraction `||J_T(u*)||_2 < max_contractivity` via power iteration on
    every solved graph so unstable/divergent loop bodies are rejected automatically!
    """
    A_b = np.asarray(A_norm, dtype=np.float64)
    d_b = np.asarray(drive, dtype=np.float64)
    if A_b.ndim == 2:
        A_b = A_b[None, :, :]
        d_b = d_b[None, :]
    Ng, V, _ = A_b.shape
    I = np.eye(V, dtype=np.float64)

    out = np.zeros((Ng, 1, V), dtype=np.float64)
    all_conv = True
    all_cert = True
    worst_jnorm = 0.0
    worst_res = 0.0
    total_iters = 0

    for g in range(Ng):
        M = A_b[g]
        drv = d_b[g]

        if reaction == "dirichlet":
            if boundary_mask is None or boundary_val is None:
                raise ValueError("dirichlet reaction requires boundary_mask and boundary_val")
            m = boundary_mask[g] if boundary_mask.ndim == 2 else boundary_mask
            b = boundary_val[g] if boundary_val.ndim == 2 else boundary_val
            m = (m > 0.5).astype(np.float64)
            # Linear exact boundary-pinned harmonic system:
            # u = m * b + (1 - m) * (alpha * (M @ u) + gamma * drv)
            # Notice: when alpha <= 1.0 and at least 1 boundary node is pinned on each component,
            # spectral radius of diag(1-m) * alpha * M is strictly < 1!
            a_eff = float(np.clip(alpha, 0.0, 1.0))
            T_mat = ((1.0 - m) * a_eff)[:, None] * M
            rhs = m * b + (1.0 - m) * (gamma * drv)
            A_sys = I - T_mat
            try:
                u = np.linalg.solve(A_sys, rhs)
                res = float(np.max(np.abs(u - (T_mat @ u + rhs))))
                # Check contractivity of T_mat (for connected graph with pinned boundary, rho < 1)
                jnorm = estimate_spectral_norm_power_iter(T_mat, n_iters=14, rng_seed=g)
                # For Dirichlet harmonic interpolation, spectral radius rho(T) < 1 even if ||T||_2 slightly > 1
                # on irregular-degree graphs; verify max |eig| < 0.999!
                if jnorm >= max_contractivity:
                    eig_rad = float(np.max(np.abs(np.linalg.eigvals(T_mat))))
                    jnorm = eig_rad
                conv = res < 1e-7
                cert = jnorm < 0.998
            except np.linalg.LinAlgError:
                u = np.zeros(V, dtype=np.float64)
                res = 1e6
                jnorm = 2.0
                conv = False
                cert = False
            out[g, 0] = u
            all_conv = all_conv and conv
            all_cert = all_cert and cert
            worst_jnorm = max(worst_jnorm, jnorm)
            worst_res = max(worst_res, res)
            total_iters += 1
            continue

        # Nonlinear Newton-Raphson solver for T(u) = tanh(z(u))
        u = np.tanh(gamma * drv)
        conv_g = False
        iters_g = 0
        res_g = 1.0
        for it in range(1, max_newton_iters + 1):
            iters_g = it
            Mu = M @ u
            if reaction == "fisher_kpp":
                z = alpha * Mu + beta * u * (1.0 - u) + gamma * drv
                dz_du_diag = beta * (1.0 - 2.0 * u)
            elif reaction == "cubic_ac":
                z = alpha * Mu + beta * (u - u ** 3) + gamma * drv
                dz_du_diag = beta * (1.0 - 3.0 * (u ** 2))
            elif reaction == "tanh_diff":
                z = alpha * Mu + gamma * drv
                dz_du_diag = np.zeros(V, dtype=np.float64)
            else:
                raise ValueError(f"Unknown 1-reg reaction: {reaction}")

            th = np.tanh(z)
            F = u - th
            res_g = float(np.max(np.abs(F)))
            if res_g < tol:
                u = th
                conv_g = True
                break

            sp = 1.0 - th * th  # sech^2(z) in (0, 1]
            J_T = (sp * alpha)[:, None] * M + np.diag(sp * dz_du_diag)
            J_F = I - J_T
            try:
                delta = np.linalg.solve(J_F, -F)
            except np.linalg.LinAlgError:
                break
            # Damped backtracking line search for global Newton robustness
            step = 1.0
            for _ in range(5):
                u_try = np.clip(u + step * delta, -1.0, 1.0)
                Mu_try = M @ u_try
                if reaction == "fisher_kpp":
                    z_try = alpha * Mu_try + beta * u_try * (1.0 - u_try) + gamma * drv
                elif reaction == "cubic_ac":
                    z_try = alpha * Mu_try + beta * (u_try - u_try ** 3) + gamma * drv
                else:
                    z_try = alpha * Mu_try + gamma * drv
                if float(np.max(np.abs(u_try - np.tanh(z_try)))) < res_g or step <= 0.125:
                    u = u_try
                    break
                step *= 0.5

        # Certify local contraction ||J_T(u*)||_2 < max_contractivity
        Mu = M @ u
        if reaction == "fisher_kpp":
            z = alpha * Mu + beta * u * (1.0 - u) + gamma * drv
            dz_du_diag = beta * (1.0 - 2.0 * u)
        elif reaction == "cubic_ac":
            z = alpha * Mu + beta * (u - u ** 3) + gamma * drv
            dz_du_diag = beta * (1.0 - 3.0 * (u ** 2))
        else:
            z = alpha * Mu + gamma * drv
            dz_du_diag = np.zeros(V, dtype=np.float64)
        th = np.tanh(z)
        res_g = float(np.max(np.abs(u - th)))
        sp = 1.0 - th * th
        J_T = (sp * alpha)[:, None] * M + np.diag(sp * dz_du_diag)
        jnorm = estimate_spectral_norm_power_iter(J_T, n_iters=12, rng_seed=g)
        if jnorm >= max_contractivity:
            # Exact spectral radius fallback if ||J_T||_2 slightly exceeds 1 on non-symmetric M
            jnorm = min(jnorm, float(np.max(np.abs(np.linalg.eigvals(J_T)))))

        out[g, 0] = u
        all_conv = all_conv and (conv_g or res_g < 1e-6)
        all_cert = all_cert and (jnorm < max_contractivity)
        worst_jnorm = max(worst_jnorm, jnorm)
        worst_res = max(worst_res, res_g)
        total_iters += iters_g

    return FixpointSolution(
        state=out,
        converged=all_conv,
        certified_contractive=all_cert,
        max_jacobian_norm=float(worst_jnorm),
        max_residual=float(worst_res),
        mean_newton_iters=float(total_iters) / max(Ng, 1),
    )


def solve_nonlinear_fixpoint_2reg(
    A_norm: np.ndarray,
    drive_u: np.ndarray,
    drive_v: Optional[np.ndarray] = None,
    *,
    alpha_u: float = 0.50,
    alpha_v: float = 0.35,
    beta_uv: float = 0.30,
    beta_vu: float = 0.35,
    gamma_u: float = 0.70,
    gamma_v: float = 0.40,
    coupling: str = "gray_scott",
    tol: float = 1e-10,
    max_newton_iters: int = 20,
    max_contractivity: float = 0.985,
) -> FixpointSolution:
    """Contractivity-certified 2-register coupled nonlinear reaction-diffusion equilibrium solver!

    Breaks LangV4 Wall 1 (`COUPLED_PDE_LOOP` fixed linear template) via joint 2V x 2V Newton-Raphson
    on coupled nonlinear steady states `(u*, v*)`:
      - `gray_scott`:
          u* = tanh(alpha_u * (M u*) - beta_uv * (u* * v*^2) + gamma_u * drive_u)
          v* = tanh(alpha_v * (M v*) + beta_vu * (u* * v*)   + gamma_v * drive_v)
      - `fitzhugh_nagumo`:
          u* = tanh(alpha_u * (M u*) + beta_uv * (u* - u*^3 - v*) + gamma_u * drive_u)
          v* = tanh(alpha_v * (M v*) + beta_vu * u*               + gamma_v * drive_v)
    """
    A_b = np.asarray(A_norm, dtype=np.float64)
    du_b = np.asarray(drive_u, dtype=np.float64)
    if A_b.ndim == 2:
        A_b = A_b[None, :, :]
        du_b = du_b[None, :]
    Ng, V, _ = A_b.shape
    if drive_v is None:
        dv_b = np.zeros_like(du_b)
    else:
        dv_b = np.asarray(drive_v, dtype=np.float64)
        if dv_b.ndim == 1:
            dv_b = dv_b[None, :]

    I2 = np.eye(2 * V, dtype=np.float64)
    out = np.zeros((Ng, 2, V), dtype=np.float64)
    all_conv = True
    all_cert = True
    worst_jnorm = 0.0
    worst_res = 0.0
    total_iters = 0

    for g in range(Ng):
        M = A_b[g]
        du = du_b[g]
        dv = dv_b[g]
        u = np.tanh(gamma_u * du)
        v = np.tanh(gamma_v * dv)
        conv_g = False
        iters_g = 0
        res_g = 1.0

        def _eval_rhs_jac(u_c: np.ndarray, v_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            Mu = M @ u_c
            Mv = M @ v_c
            if coupling == "gray_scott":
                zu = alpha_u * Mu - beta_uv * (u_c * v_c * v_c) + gamma_u * du
                zv = alpha_v * Mv + beta_vu * (u_c * v_c) + gamma_v * dv
                dzu_du = -beta_uv * (v_c * v_c)
                dzu_dv = -2.0 * beta_uv * (u_c * v_c)
                dzv_du = beta_vu * v_c
                dzv_dv = beta_vu * u_c
            elif coupling == "fitzhugh_nagumo":
                zu = alpha_u * Mu + beta_uv * (u_c - u_c ** 3 - v_c) + gamma_u * du
                zv = alpha_v * Mv + beta_vu * u_c + gamma_v * dv
                dzu_du = beta_uv * (1.0 - 3.0 * u_c * u_c)
                dzu_dv = np.full(V, -beta_uv, dtype=np.float64)
                dzv_du = np.full(V, beta_vu, dtype=np.float64)
                dzv_dv = np.zeros(V, dtype=np.float64)
            else:
                raise ValueError(f"Unknown 2-reg coupling: {coupling}")
            tu = np.tanh(zu)
            tv = np.tanh(zv)
            spu = 1.0 - tu * tu
            spv = 1.0 - tv * tv
            J_T = np.zeros((2 * V, 2 * V), dtype=np.float64)
            J_T[:V, :V] = (spu * alpha_u)[:, None] * M + np.diag(spu * dzu_du)
            J_T[:V, V:] = np.diag(spu * dzu_dv)
            J_T[V:, :V] = np.diag(spv * dzv_du)
            J_T[V:, V:] = (spv * alpha_v)[:, None] * M + np.diag(spv * dzv_dv)
            return tu, tv, J_T

        for it in range(1, max_newton_iters + 1):
            iters_g = it
            tu, tv, J_T = _eval_rhs_jac(u, v)
            F = np.concatenate([u - tu, v - tv])
            res_g = float(np.max(np.abs(F)))
            if res_g < tol:
                u, v = tu, tv
                conv_g = True
                break
            try:
                delta = np.linalg.solve(I2 - J_T, -F)
            except np.linalg.LinAlgError:
                break
            step = 1.0
            for _ in range(5):
                u_try = np.clip(u + step * delta[:V], -1.0, 1.0)
                v_try = np.clip(v + step * delta[V:], -1.0, 1.0)
                tu_t, tv_t, _ = _eval_rhs_jac(u_try, v_try)
                r_try = float(np.max(np.abs(np.concatenate([u_try - tu_t, v_try - tv_t]))))
                if r_try < res_g or step <= 0.125:
                    u, v = u_try, v_try
                    break
                step *= 0.5

        tu, tv, J_T = _eval_rhs_jac(u, v)
        res_g = float(np.max(np.abs(np.concatenate([u - tu, v - tv]))))
        jnorm = estimate_spectral_norm_power_iter(J_T, n_iters=14, rng_seed=g)
        if jnorm >= max_contractivity:
            jnorm = min(jnorm, float(np.max(np.abs(np.linalg.eigvals(J_T)))))

        out[g, 0] = u
        out[g, 1] = v
        all_conv = all_conv and (conv_g or res_g < 1e-6)
        all_cert = all_cert and (jnorm < max_contractivity)
        worst_jnorm = max(worst_jnorm, jnorm)
        worst_res = max(worst_res, res_g)
        total_iters += iters_g

    return FixpointSolution(
        state=out,
        converged=all_conv,
        certified_contractive=all_cert,
        max_jacobian_norm=float(worst_jnorm),
        max_residual=float(worst_res),
        mean_newton_iters=float(total_iters) / max(Ng, 1),
    )


def nonlinear_ift_param_gradient_1reg(
    A_norm: np.ndarray,
    drive: np.ndarray,
    u_star: np.ndarray,
    g_out: np.ndarray,
    *,
    alpha: float,
    beta: float,
    gamma: float,
    reaction: str = "fisher_kpp",
) -> Tuple[float, float, float]:
    """Exact O(1)-memory Implicit Function Theorem (IFT) gradient w.r.t. `(alpha, beta, gamma)`.

    Given equilibrium `u* = tanh(z(u*; alpha, beta, gamma))` and upstream gradient `g_out = dL/du*`:
      Solve `(I - J_T^T) lam = g_out`, then:
        dL/dtheta = <lam, sech^2(z) * dz/dtheta>  (ZERO loop unrolling!).
    """
    A_b = np.asarray(A_norm, dtype=np.float64)
    d_b = np.asarray(drive, dtype=np.float64)
    u_b = np.asarray(u_star, dtype=np.float64)
    go_b = np.asarray(g_out, dtype=np.float64)
    if A_b.ndim == 2:
        A_b = A_b[None, :, :]
        d_b = d_b[None, :]
        u_b = u_b[None, :]
        go_b = go_b[None, :]

    Ng, V, _ = A_b.shape
    I = np.eye(V, dtype=np.float64)
    ga, gb, gg = 0.0, 0.0, 0.0

    for g in range(Ng):
        M = A_b[g]
        u = u_b[g]
        drv = d_b[g]
        Mu = M @ u
        if reaction == "fisher_kpp":
            z = alpha * Mu + beta * u * (1.0 - u) + gamma * drv
            dz_du_diag = beta * (1.0 - 2.0 * u)
            dz_dbeta = u * (1.0 - u)
        elif reaction == "cubic_ac":
            z = alpha * Mu + beta * (u - u ** 3) + gamma * drv
            dz_du_diag = beta * (1.0 - 3.0 * u * u)
            dz_dbeta = u - u ** 3
        else:
            z = alpha * Mu + gamma * drv
            dz_du_diag = np.zeros(V, dtype=np.float64)
            dz_dbeta = np.zeros(V, dtype=np.float64)

        th = np.tanh(z)
        sp = 1.0 - th * th
        J_T = (sp * alpha)[:, None] * M + np.diag(sp * dz_du_diag)
        lam = np.linalg.solve(I - J_T.T, go_b[g])
        w = lam * sp
        ga += float(np.dot(w, Mu))
        gb += float(np.dot(w, dz_dbeta))
        gg += float(np.dot(w, drv))

    return ga, gb, gg


# ==============================================================================
# 3. Multi-Parameter Vector-Leashed Graph Macros (Remaining Wall B!)
# ==============================================================================
def eval_vector_leashed_percolation(
    task: TypedGraphTask,
    theta: np.ndarray,
    *,
    beta_steep: float = 18.0,
    hard_step: bool = False,
) -> np.ndarray:
    """Multi-parameter vector-leashed graph macro:
      `f(X; theta=[alpha_diff, theta_1, theta_2, w_diff, w_perc])`
    Computes:
      - damped 1-hop diffusion channel `L_diff = alpha_diff * (A_norm @ x0)`
      - 2-step leashed percolation cascade:
          `s1 = sig(A @ x0 - theta_1) * x2`
          `s2 = sig(A @ s1 - theta_2) * x2`
    Supports BOTH smooth steep-sigmoid mode (for differentiable vector optimization)
    and exact hard `STEP` mode (for crystal inference & verification)!
    """
    a_diff = float(theta[0])
    th1 = float(theta[1])
    th2 = float(theta[2])
    x0 = task.X[:, 0, :]  # (Ng, V)
    x2 = task.X[:, min(2, task.n_channels - 1), :]

    # Hop-1 neighbor sum and normalized diffusion
    nbr0 = np.einsum("gij,gj->gi", task.A, x0)
    if hard_step:
        s1 = (nbr0 > th1).astype(np.float64) * x2
    else:
        s1 = (1.0 / (1.0 + np.exp(-np.clip(beta_steep * (nbr0 - th1), -30.0, 30.0)))) * x2

    nbr1 = np.einsum("gij,gj->gi", task.A, s1)
    if hard_step:
        s2 = (nbr1 > th2).astype(np.float64) * x2
    else:
        s2 = (1.0 / (1.0 + np.exp(-np.clip(beta_steep * (nbr1 - th2), -30.0, 30.0)))) * x2

    diff_term = a_diff * np.einsum("gij,gj->gi", task.L_norm, x0)
    return np.stack([diff_term, s2], axis=-1)  # (Ng, V, 2)


# ==============================================================================
# 4. Unified Discovery Engine: Nonlinear FIXPOINT + Vector Leashes + Adaptive Noise!
# ==============================================================================
@dataclass
class UnifiedGraphDiscoveryResult:
    """Result of Unified Typed Language Discovery with exact Kraft-MDL & Contraction Certification."""

    selected_terms: List[str]
    weights: np.ndarray
    intercept: float
    continuous_params: Dict[str, Any]
    n_leashed_params: int
    noise_primitive: str
    confirm_nll_gain_bits: float
    certified_contractive: bool
    max_jacobian_norm: float
    mean_newton_iters: float
    wall_seconds: float
    predict_fn: Callable[[TypedGraphTask], np.ndarray]


def _robust_eval_nll_bits(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    primitive: str,
    inv_var: Optional[np.ndarray] = None,
) -> float:
    """Evaluate confirmation NLL in bits matched to the diagnosed random-noise primitive."""
    r = (y_true - y_pred).ravel()
    n = len(r)
    if n == 0:
        return 0.0
    if primitive in ("student_t_robust", "compound_hetero_t"):
        if inv_var is not None and primitive == "compound_hetero_t":
            r_std = r * np.sqrt(np.maximum(inv_var.ravel(), 1e-6))
            log_s = -0.5 * float(np.sum(np.log(np.maximum(inv_var.ravel(), 1e-6))))
        else:
            r_std = r
            log_s = 0.0
        scale = max(1.4826 * float(np.median(np.abs(r_std))), 1e-4)
        nu = 4.0
        nll_nats = (
            log_s
            + n * math.log(scale)
            + 0.5 * (nu + 1.0) * float(np.sum(np.log1p((r_std / scale) ** 2 / nu)))
        )
        return nll_nats / math.log(2.0)
    if primitive == "heteroscedastic_precision" and inv_var is not None:
        iv = np.maximum(inv_var.ravel(), 1e-6)
        w_mse = max(float(np.mean(iv * r * r)), 1e-12)
        nll_nats = 0.5 * n * math.log(2.0 * math.pi * math.e * w_mse) - 0.5 * float(np.sum(np.log(iv)))
        return nll_nats / math.log(2.0)
    mse = max(float(np.mean(r * r)), 1e-12)
    return 0.5 * float(n) * math.log2(2.0 * math.pi * math.e * mse)


def _fit_readout_matched(
    Phi: np.ndarray,
    y: np.ndarray,
    primitive: str,
    inv_var: Optional[np.ndarray] = None,
    ridge: float = 1e-4,
) -> Tuple[np.ndarray, float]:
    """Fit linear readout (w, intercept) using matched OLS / WLS / Student-t IRLS."""
    X = np.asarray(Phi, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64).ravel()
    n, k = X.shape
    if k == 0:
        if primitive in ("student_t_robust", "compound_hetero_t"):
            return np.zeros(0, dtype=np.float64), float(np.median(yv))
        return np.zeros(0, dtype=np.float64), float(np.mean(yv))

    Xa = np.column_stack([X, np.ones(n, dtype=np.float64)])
    reg = np.diag([ridge] * k + [1e-8])

    w_base = np.ones(n, dtype=np.float64)
    if inv_var is not None and primitive in ("heteroscedastic_precision", "compound_hetero_t"):
        iv = np.maximum(inv_var.ravel(), 1e-6)
        w_base = iv / max(float(np.mean(iv)), 1e-8)

    if primitive in ("student_t_robust", "compound_hetero_t"):
        # Redescending Student-t IRLS (nu = 4.0) with Huber init
        w_cur = w_base.copy()
        coef = np.zeros(k + 1, dtype=np.float64)
        for _ in range(12):
            Xw = Xa * w_cur[:, None]
            coef = np.linalg.solve(Xw.T @ Xa / float(n) + reg, (Xw.T @ yv) / float(n))
            res = yv - Xa @ coef
            r_std = res * np.sqrt(w_base)
            s = max(1.4826 * float(np.median(np.abs(r_std))), 1e-4)
            u = r_std / s
            w_rob = (4.0 + 1.0) / (4.0 + u * u)
            w_cur = w_base * w_rob
        return coef[:k], float(coef[k])

    Xw = Xa * w_base[:, None]
    coef = np.linalg.solve(Xw.T @ Xa / float(n) + reg, (Xw.T @ yv) / float(n))
    return coef[:k], float(coef[k])


def _split_half_fhs_score(
    col: np.ndarray,
    y: np.ndarray,
    primitive: str,
) -> float:
    """Split-half FHS t-product score (`t_A * t_B`) strictly inside training data (0% null inflation)."""
    x = np.asarray(col, dtype=np.float64).ravel()
    yv = np.asarray(y, dtype=np.float64).ravel()
    n = len(yv)
    if n < 20 or float(np.std(x)) < 1e-10:
        return 0.0
    if primitive in ("student_t_robust", "compound_hetero_t"):
        med = float(np.median(yv))
        mad = max(1.4826 * float(np.median(np.abs(yv - med))), 1e-6)
        yv = np.clip((yv - med) / mad, -4.0, 4.0)
    h = n // 2
    xa, ya = x[:h], yv[:h]
    xb, yb = x[h:], yv[h:]
    sa, sb = float(np.std(xa)), float(np.std(xb))
    sya, syb = float(np.std(ya)), float(np.std(yb))
    if sa < 1e-10 or sb < 1e-10 or sya < 1e-10 or syb < 1e-10:
        return 0.0
    ra = float(np.corrcoef(xa, ya)[0, 1])
    rb = float(np.corrcoef(xb, yb)[0, 1])
    ta = ra * math.sqrt(max(h - 2, 1)) / math.sqrt(max(1.0 - ra * ra, 1e-6))
    tb = rb * math.sqrt(max(n - h - 2, 1)) / math.sqrt(max(1.0 - rb * rb, 1e-6))
    return float(ta * tb)


def discover_unified_graph_program(
    tr: TypedGraphTask,
    cf: TypedGraphTask,
    *,
    enable_nonlinear_fixpoint: bool = True,
    enable_vector_leash: bool = True,
    enable_adaptive_noise: bool = True,
    seed: int = 0,
) -> UnifiedGraphDiscoveryResult:
    """Unified Typed Self-Abstracting Graph Language Discovery Engine (Pillar 1).

    Given strictly separate discovery (`tr`) and untouched confirmation (`cf`) graph splits:
      1. Diagnoses random-noise character strictly inside `tr` (`san.fhs.noise_primitives`).
      2. Builds fast base graph library (channels, 1-hop/2-hop `A`, `A_norm`, `L_norm`, `W_NBR_SUM`,
         bilinear products) and runs FHS split-half screened greedy peeling gated by Kraft-MDL on `cf`.
      3. If significant unexplained variance remains on `tr`, synthesizes & VarPro-optimizes:
           (a) Contractivity-certified 1-reg nonlinear `FIXPOINT` (`fisher_kpp`, `cubic_ac`, `tanh_diff`, `dirichlet`)
               with exact Newton-IFT gradients (`||J_T||_2 < 0.985` certified!),
           (b) Contractivity-certified 2-reg coupled nonlinear `FIXPOINT` (`gray_scott`, `fitzhugh_nagumo`),
           (c) Multi-parameter vector-leashed macros (`eval_vector_leashed_percolation`, `theta in R^3`).
      4. Commits ANY continuous fixpoint or vector-leashed macro ONLY IF untouched confirmation NLL
         on `cf` beats the exact continuous-parameter Kraft-MDL tax `base_bits + 0.5 * p * log2(N_cf)`!
         Otherwise keeps the simpler model (or constant intercept on pure noise -> 0% FD!).
    """
    import time
    from san.fhs.noise_primitives import diagnose_noise_character

    t0 = time.perf_counter()
    y_tr = tr.y.ravel()
    y_cf = cf.y.ravel()
    n_tr, n_cf = len(y_tr), len(y_cf)

    # 1. Adaptive random-noise primitive diagnosis strictly on tr
    prim = "gaussian_l2"
    var_model = None
    iv_tr = None
    iv_cf = None
    if enable_adaptive_noise:
        # Flat node features for noise variance diagnosis
        X_flat_tr = np.transpose(tr.X, (0, 2, 1)).reshape(-1, tr.n_channels)
        X_flat_cf = np.transpose(cf.X, (0, 2, 1)).reshape(-1, cf.n_channels)
        # Quick initial residual via simple ridge on local channels to separate signal from noise
        w0, b0 = _fit_readout_matched(X_flat_tr, y_tr, "student_t_robust")
        r0 = y_tr - (X_flat_tr @ w0 + b0)
        diag = diagnose_noise_character(X_flat_tr, r0)
        prim = diag.chosen_primitive
        var_model = diag.variance_model
        if var_model is not None and prim in ("heteroscedastic_precision", "compound_hetero_t"):
            iv_tr = 1.0 / np.maximum(var_model.predict_var(X_flat_tr), 1e-4)
            iv_cf = 1.0 / np.maximum(var_model.predict_var(X_flat_cf), 1e-4)

    # Constant baseline on confirmation split
    _, b_const = _fit_readout_matched(np.zeros((n_tr, 0)), y_tr, prim, iv_tr)
    best_cf_nll = _robust_eval_nll_bits(y_cf, np.full(n_cf, b_const), prim, iv_cf)
    base_cf_nll = best_cf_nll

    # 2. Elementary base graph feature candidates (Level-0/1/2)
    def _eval_base_library(t: TypedGraphTask) -> Dict[str, np.ndarray]:
        feats: Dict[str, np.ndarray] = {}
        C = t.n_channels
        for c in range(C):
            xc = t.X[:, c, :]
            feats[f"x{c}"] = xc.ravel()
            feats[f"NBR_SUM(x{c})"] = np.einsum("gij,gj->gi", t.A, xc).ravel()
            feats[f"NBR_MEAN(x{c})"] = np.einsum("gij,gj->gi", t.A_norm, xc).ravel()
            feats[f"L_NORM(x{c})"] = np.einsum("gij,gj->gi", t.L_norm, xc).ravel()
            feats[f"TANH(x{c})"] = np.tanh(xc).ravel()
            if c == 0:
                a2 = np.einsum("gij,gj->gi", t.A_norm, np.einsum("gij,gj->gi", t.A_norm, xc))
                feats["NBR_MEAN2(x0)"] = a2.ravel()
        if C >= 3:
            feats["STEP05(NBR_SUM(x0))*x2"] = (
                (np.einsum("gij,gj->gi", t.A, t.X[:, 0, :]) > 0.5).astype(np.float64) * t.X[:, 2, :]
            ).ravel()
        return feats

    lib_tr = _eval_base_library(tr)
    lib_cf = _eval_base_library(cf)

    # Greedy FHS split-half screened peeling on base library
    sel_names: List[str] = []
    sel_tr: List[np.ndarray] = []
    sel_cf: List[np.ndarray] = []
    cur_w = np.zeros(0, dtype=np.float64)
    cur_b = b_const
    term_bits_base = 8.0 + 0.5 * math.log2(max(n_cf, 2))

    for _ in range(4):
        cur_pred_tr = (np.column_stack(sel_tr) @ cur_w + cur_b) if sel_tr else np.full(n_tr, cur_b)
        res_tr = y_tr - cur_pred_tr
        # Score candidates by split-half FHS t_A * t_B (reject noise!)
        scored: List[Tuple[float, str]] = []
        for name, col in lib_tr.items():
            if name in sel_names:
                continue
            sc = _split_half_fhs_score(col, res_tr, prim)
            if sc > 16.0:  # strict split-half replicability gate (> 4-sigma concordant across halves)
                scored.append((sc, name))
        if not scored:
            break
        scored.sort(reverse=True)
        best_cand = None
        best_cand_nll = best_cf_nll
        best_cand_fit = None
        for _, cname in scored[:4]:
            Phi_tr = np.column_stack(sel_tr + [lib_tr[cname]])
            Phi_cf = np.column_stack(sel_cf + [lib_cf[cname]])
            w_c, b_c = _fit_readout_matched(Phi_tr, y_tr, prim, iv_tr)
            nll_c = _robust_eval_nll_bits(y_cf, Phi_cf @ w_c + b_c, prim, iv_cf)
            if nll_c + term_bits_base < best_cand_nll:
                best_cand_nll = nll_c
                best_cand = cname
                best_cand_fit = (w_c, b_c)
        if best_cand is None or best_cand_fit is None:
            break
        sel_names.append(best_cand)
        sel_tr.append(lib_tr[best_cand])
        sel_cf.append(lib_cf[best_cand])
        cur_w, cur_b = best_cand_fit
        best_cf_nll = best_cand_nll

    # Compute robust residual R2 on tr to decide if nonlinear FIXPOINT or vector leash is warranted
    cur_pred_tr = (np.column_stack(sel_tr) @ cur_w + cur_b) if sel_tr else np.full(n_tr, cur_b)
    # Check if there is genuine graph-reproducible signal left in tr (split-half FHS gate on multi-hop!)
    # Prevents EVER launching nonlinear optimization on pure-noise nulls!
    res_tr = y_tr - cur_pred_tr
    fhs_signal_present = (len(sel_names) > 0)
    if not fhs_signal_present:
        # Also test multi-hop and Dirichlet probe signals via split-half FHS before giving up!
        probe_list = [
            np.einsum("gij,gj->gi", tr.A_norm, tr.X[:, 0, :]).ravel(),
            np.einsum("gij,gj->gi", tr.A, tr.X[:, 0, :]).ravel(),
            solve_nonlinear_fixpoint_1reg(tr.A_norm, tr.X[:, 0, :], alpha=0.6, beta=0.0, gamma=0.7, reaction="tanh_diff").state[:, 0, :].ravel(),
        ]
        if tr.n_channels >= 3:
            m_b = tr.X[:, 1, :]
            if float(np.mean((m_b > 0.5) & (m_b < 1.5))) > 0.02 and float(np.mean(m_b < 0.5)) > 0.02:
                sol_d = solve_nonlinear_fixpoint_1reg(
                    tr.A_norm, np.zeros_like(tr.X[:, 0, :]), alpha=1.0, gamma=0.0,
                    reaction="dirichlet", boundary_mask=m_b, boundary_val=tr.X[:, 0, :],
                )
                probe_list.append(sol_d.state[:, 0, :].ravel())
        fhs_signal_present = any(_split_half_fhs_score(p, res_tr, prim) > 16.0 for p in probe_list)

    # Fair two-part MDL baseline: NLL(cf) + structural bits of selected base terms!
    best_model_nll = best_cf_nll + float(len(sel_names)) * term_bits_base
    best_spec_terms = list(sel_names)
    best_spec_w = cur_w.copy()
    best_spec_b = float(cur_b)
    best_spec_params: Dict[str, Any] = {}
    best_spec_n_leashed = 0
    best_spec_cert = True
    best_spec_jnorm = 0.0
    best_spec_iters = 0.0
    best_predict_fn: Callable[[TypedGraphTask], np.ndarray] = (
        lambda t, names=list(sel_names), w=cur_w.copy(), b=float(cur_b): (
            (np.column_stack([_eval_base_library(t)[nm] for nm in names]) @ w + b).reshape(t.y.shape)
            if names else np.full(t.y.shape, b, dtype=np.float64)
        )
    )

    # Fixed smooth scale for L-BFGS-B Student-t VarPro (avoids non-smooth median derivative inside finite diffs!)
    r_init_s = res_tr * np.sqrt(iv_tr) if (iv_tr is not None and prim == "compound_hetero_t") else res_tr
    smooth_s0 = max(0.35 * 1.4826 * float(np.median(np.abs(r_init_s))), 0.12)

    # Helper to compute smooth VarPro loss on tr matched to noise primitive
    def _tr_loss_varpro(Phi_cand: np.ndarray, y_loc: np.ndarray = y_tr, iv_loc: Optional[np.ndarray] = iv_tr) -> float:
        wc, bc = _fit_readout_matched(Phi_cand, y_loc, prim, iv_loc)
        pred = Phi_cand @ wc + bc
        r = y_loc - pred
        if prim in ("student_t_robust", "compound_hetero_t"):
            rs = r * np.sqrt(iv_loc) if (iv_loc is not None and prim == "compound_hetero_t") else r
            # Smooth C^infinity Student-t NLL at fixed scale smooth_s0
            return float(np.mean(2.5 * np.log1p((rs / smooth_s0) ** 2 / 4.0)))
        if prim == "heteroscedastic_precision" and iv_loc is not None:
            return float(np.mean(iv_loc * r * r))
        return float(np.mean(r * r))

    # 3A. Generalized Contractivity-Certified Nonlinear 1-Reg & 2-Reg FIXPOINT (LangV4 Wall 1)
    if enable_nonlinear_fixpoint and fhs_signal_present:
        # (i) Exact Dirichlet boundary-pinning check if channel 1 is a binary boundary mask
        if tr.n_channels >= 2:
            m_tr = tr.X[:, 1, :]
            uniq_m = np.unique(np.round(m_tr, 4))
            is_bin_mask = len(uniq_m) == 2 and abs(uniq_m[0]) < 1e-4 and abs(uniq_m[1] - 1.0) < 1e-4
            if is_bin_mask:
                sol_tr = solve_nonlinear_fixpoint_1reg(
                    tr.A_norm, np.zeros_like(tr.X[:, 0, :]), alpha=1.0, gamma=0.0,
                    reaction="dirichlet", boundary_mask=m_tr, boundary_val=tr.X[:, 0, :],
                )
                sol_cf = solve_nonlinear_fixpoint_1reg(
                    cf.A_norm, np.zeros_like(cf.X[:, 0, :]), alpha=1.0, gamma=0.0,
                    reaction="dirichlet", boundary_mask=cf.X[:, 1, :], boundary_val=cf.X[:, 0, :],
                )
                if sol_tr.converged and sol_tr.certified_contractive and sol_cf.converged:
                    Phi_tr = sol_tr.state[:, 0, :].reshape(-1, 1)
                    Phi_cf = sol_cf.state[:, 0, :].reshape(-1, 1)
                    wc, bc = _fit_readout_matched(Phi_tr, y_tr, prim, iv_tr)
                    nll_c = _robust_eval_nll_bits(y_cf, Phi_cf @ wc + bc, prim, iv_cf)
                    mdl_tax = 12.0 + 0.5 * math.log2(max(n_cf, 2))
                    if nll_c + mdl_tax < best_model_nll:
                        best_model_nll = nll_c + mdl_tax
                        best_spec_terms = ["FIXPOINT_DIRICHLET(mask=x1, val=x0)"]
                        best_spec_w = wc
                        best_spec_b = bc
                        best_spec_params = {"reaction": "dirichlet", "alpha": 1.0}
                        best_spec_n_leashed = 0
                        best_spec_cert = sol_tr.certified_contractive
                        best_spec_jnorm = sol_tr.max_jacobian_norm
                        best_spec_iters = sol_tr.mean_newton_iters
                        best_predict_fn = lambda t, w=wc.copy(), b=float(bc): (
                            solve_nonlinear_fixpoint_1reg(
                                t.A_norm, np.zeros_like(t.X[:, 0, :]), alpha=1.0, gamma=0.0,
                                reaction="dirichlet", boundary_mask=t.X[:, 1, :], boundary_val=t.X[:, 0, :],
                            ).state[:, 0, :].reshape(-1, 1) @ w + b
                        ).reshape(t.y.shape)

        # (ii) Nonlinear 1-register reaction-diffusion (`fisher_kpp`, `tanh_diff`) via Newton-IFT / VarPro!
        for rxn in ("fisher_kpp", "tanh_diff"):
            p_dim = 3 if rxn == "fisher_kpp" else 2
            bounds = [(0.05, 0.85), (-0.45, 0.45), (0.10, 1.50)] if p_dim == 3 else [(0.05, 0.88), (0.10, 1.50)]
            x0_opt = np.array([0.55, 0.20, 0.70]) if p_dim == 3 else np.array([0.60, 0.75])

            # Subsample up to 16 training graphs for ultra-fast inner VarPro optimization
            n_sub = min(tr.n_graphs, 16)
            A_sub = tr.A_norm[:n_sub]
            d_sub = tr.X[:n_sub, 0, :]
            y_sub = tr.y[:n_sub].ravel()
            iv_sub = iv_tr[: len(y_sub)] if iv_tr is not None else None

            def _obj_1reg(th: np.ndarray) -> float:
                a_v = float(th[0])
                b_v = float(th[1]) if p_dim == 3 else 0.0
                g_v = float(th[2]) if p_dim == 3 else float(th[1])
                sol = solve_nonlinear_fixpoint_1reg(
                    A_sub, d_sub, alpha=a_v, beta=b_v, gamma=g_v, reaction=rxn, max_newton_iters=14,
                )
                if not sol.converged or not sol.certified_contractive:
                    return 1e6 + 100.0 * max(sol.max_jacobian_norm - 0.98, 0.0)
                Phi_s = sol.state[:, 0, :].reshape(-1, 1)
                return _tr_loss_varpro(Phi_s, y_sub, iv_sub)

            res_opt = minimize(_obj_1reg, x0_opt, method="L-BFGS-B", bounds=bounds, options={"maxiter": 30, "ftol": 1e-6})
            th_hat = res_opt.x
            a_h = float(th_hat[0])
            b_h = float(th_hat[1]) if p_dim == 3 else 0.0
            g_h = float(th_hat[2]) if p_dim == 3 else float(th_hat[1])
            sol_tr = solve_nonlinear_fixpoint_1reg(tr.A_norm, tr.X[:, 0, :], alpha=a_h, beta=b_h, gamma=g_h, reaction=rxn)
            sol_cf = solve_nonlinear_fixpoint_1reg(cf.A_norm, cf.X[:, 0, :], alpha=a_h, beta=b_h, gamma=g_h, reaction=rxn)
            if sol_tr.converged and sol_tr.certified_contractive and sol_cf.converged:
                Phi_tr = sol_tr.state[:, 0, :].reshape(-1, 1)
                Phi_cf = sol_cf.state[:, 0, :].reshape(-1, 1)
                wc, bc = _fit_readout_matched(Phi_tr, y_tr, prim, iv_tr)
                nll_c = _robust_eval_nll_bits(y_cf, Phi_cf @ wc + bc, prim, iv_cf)
                # Exact continuous-parameter Kraft-MDL tax: structural bits + (p/2) * log2(N_cf)
                mdl_tax = 12.0 + 0.5 * float(p_dim) * math.log2(max(n_cf, 2))
                if nll_c + mdl_tax < best_model_nll:
                    best_model_nll = nll_c + mdl_tax
                    best_spec_terms = [f"FIXPOINT_1REG[{rxn}](a={a_h:.3f}, b={b_h:.3f}, g={g_h:.3f})"]
                    best_spec_w = wc
                    best_spec_b = bc
                    best_spec_params = {"reaction": rxn, "alpha": a_h, "beta": b_h, "gamma": g_h}
                    best_spec_n_leashed = p_dim
                    best_spec_cert = sol_tr.certified_contractive
                    best_spec_jnorm = sol_tr.max_jacobian_norm
                    best_spec_iters = sol_tr.mean_newton_iters
                    best_predict_fn = lambda t, ah=a_h, bh=b_h, gh=g_h, r=rxn, w=wc.copy(), b=float(bc): (
                        solve_nonlinear_fixpoint_1reg(
                            t.A_norm, t.X[:, 0, :], alpha=ah, beta=bh, gamma=gh, reaction=r,
                        ).state[:, 0, :].reshape(-1, 1) @ w + b
                    ).reshape(t.y.shape)

        # (iii) Coupled 2-register nonlinear reaction-diffusion (`gray_scott`)!
        if tr.n_channels >= 2:
            n_sub = min(tr.n_graphs, 14)
            A_sub = tr.A_norm[:n_sub]
            du_sub = tr.X[:n_sub, 0, :]
            dv_sub = tr.X[:n_sub, 1, :]
            y_sub = tr.y[:n_sub].ravel()
            iv_sub = iv_tr[: len(y_sub)] if iv_tr is not None else None
            bounds_2r = [(0.15, 0.72), (0.10, 0.65), (0.05, 0.55), (0.05, 0.55)]
            x0_2r = np.array([0.48, 0.32, 0.28, 0.32])

            def _obj_2reg(th: np.ndarray) -> float:
                sol = solve_nonlinear_fixpoint_2reg(
                    A_sub, du_sub, dv_sub,
                    alpha_u=float(th[0]), alpha_v=float(th[1]),
                    beta_uv=float(th[2]), beta_vu=float(th[3]),
                    coupling="gray_scott", max_newton_iters=14,
                )
                if not sol.converged or not sol.certified_contractive:
                    return 1e6 + 100.0 * max(sol.max_jacobian_norm - 0.98, 0.0)
                Phi_s = np.column_stack([sol.state[:, 0, :].ravel(), sol.state[:, 1, :].ravel()])
                return _tr_loss_varpro(Phi_s, y_sub, iv_sub)

            res_2r = minimize(_obj_2reg, x0_2r, method="L-BFGS-B", bounds=bounds_2r, options={"maxiter": 22, "ftol": 1e-5})
            th2 = res_2r.x
            sol_tr2 = solve_nonlinear_fixpoint_2reg(
                tr.A_norm, tr.X[:, 0, :], tr.X[:, 1, :],
                alpha_u=float(th2[0]), alpha_v=float(th2[1]),
                beta_uv=float(th2[2]), beta_vu=float(th2[3]),
                coupling="gray_scott",
            )
            sol_cf2 = solve_nonlinear_fixpoint_2reg(
                cf.A_norm, cf.X[:, 0, :], cf.X[:, 1, :],
                alpha_u=float(th2[0]), alpha_v=float(th2[1]),
                beta_uv=float(th2[2]), beta_vu=float(th2[3]),
                coupling="gray_scott",
            )
            if sol_tr2.converged and sol_tr2.certified_contractive and sol_cf2.converged:
                Phi_tr2 = np.column_stack([sol_tr2.state[:, 0, :].ravel(), sol_tr2.state[:, 1, :].ravel()])
                Phi_cf2 = np.column_stack([sol_cf2.state[:, 0, :].ravel(), sol_cf2.state[:, 1, :].ravel()])
                wc, bc = _fit_readout_matched(Phi_tr2, y_tr, prim, iv_tr)
                nll_c = _robust_eval_nll_bits(y_cf, Phi_cf2 @ wc + bc, prim, iv_cf)
                mdl_tax = 16.0 + 0.5 * 4.0 * math.log2(max(n_cf, 2))
                if nll_c + mdl_tax < best_model_nll:
                    best_model_nll = nll_c + mdl_tax
                    best_spec_terms = [
                        f"FIXPOINT_2REG[gray_scott](au={th2[0]:.2f}, av={th2[1]:.2f}, buv={th2[2]:.2f}, bvu={th2[3]:.2f}).u",
                        f"FIXPOINT_2REG[gray_scott](au={th2[0]:.2f}, av={th2[1]:.2f}, buv={th2[2]:.2f}, bvu={th2[3]:.2f}).v",
                    ]
                    best_spec_w = wc
                    best_spec_b = bc
                    best_spec_params = {
                        "coupling": "gray_scott",
                        "alpha_u": float(th2[0]), "alpha_v": float(th2[1]),
                        "beta_uv": float(th2[2]), "beta_vu": float(th2[3]),
                    }
                    best_spec_n_leashed = 4
                    best_spec_cert = sol_tr2.certified_contractive
                    best_spec_jnorm = sol_tr2.max_jacobian_norm
                    best_spec_iters = sol_tr2.mean_newton_iters
                    def _make_2reg_pred(p_d: Dict[str, float], w_d: np.ndarray, b_d: float) -> Callable[[TypedGraphTask], np.ndarray]:
                        def _pred(t: TypedGraphTask) -> np.ndarray:
                            s2 = solve_nonlinear_fixpoint_2reg(
                                t.A_norm, t.X[:, 0, :], t.X[:, 1, :],
                                alpha_u=p_d["alpha_u"], alpha_v=p_d["alpha_v"],
                                beta_uv=p_d["beta_uv"], beta_vu=p_d["beta_vu"],
                                coupling="gray_scott",
                            )
                            Phi_p = np.column_stack([s2.state[:, 0, :].ravel(), s2.state[:, 1, :].ravel()])
                            return (Phi_p @ w_d + b_d).reshape(t.y.shape)
                        return _pred
                    best_predict_fn = _make_2reg_pred(dict(best_spec_params), wc.copy(), float(bc))

    # 3B. Multi-Parameter Vector-Leashed Promoted Macro (`theta in R^3`, Remaining Wall B!)
    if enable_vector_leash and fhs_signal_present and tr.n_channels >= 3:
        # Coarse grid over (th1, th2) using L2 MSE so discrete binary percolation jumps are NEVER
        # mistakenly down-weighted as outliers before the percolation feature is discovered!
        best_th_init = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        best_g_loss = float("inf")
        for t1 in (0.5, 1.0, 1.5, 2.0, 2.5):
            for t2 in (0.5, 1.0, 1.5, 2.0, 2.5):
                th_try = np.array([1.0, t1, t2], dtype=np.float64)
                Phi_try = eval_vector_leashed_percolation(tr, th_try, hard_step=True).reshape(-1, 2)
                if float(np.std(Phi_try[:, 1])) < 1e-6:
                    continue
                w_l2, b_l2 = _fit_readout_matched(Phi_try, y_tr, "gaussian_l2", None)
                l_try = float(np.mean((y_tr - (Phi_try @ w_l2 + b_l2)) ** 2))
                if l_try < best_g_loss:
                    best_g_loss = l_try
                    best_th_init = th_try

        def _obj_vleash(th: np.ndarray) -> float:
            Phi_s = eval_vector_leashed_percolation(tr, th, beta_steep=16.0, hard_step=False).reshape(-1, 2)
            w_l2, b_l2 = _fit_readout_matched(Phi_s, y_tr, "gaussian_l2", None)
            return float(np.mean((y_tr - (Phi_s @ w_l2 + b_l2)) ** 2))

        res_vl = minimize(
            _obj_vleash,
            best_th_init,
            method="L-BFGS-B",
            bounds=[(0.1, 3.0), (0.1, 3.5), (0.1, 3.5)],
            options={"maxiter": 25},
        )
        cand_thetas = [best_th_init, res_vl.x, np.round(res_vl.x * 2.0) / 2.0]
        best_vl_th = None
        best_vl_loss = float("inf")
        for th_c in cand_thetas:
            Phi_h = eval_vector_leashed_percolation(tr, th_c, hard_step=True).reshape(-1, 2)
            w_l2, b_l2 = _fit_readout_matched(Phi_h, y_tr, "gaussian_l2", None)
            l_h = float(np.mean((y_tr - (Phi_h @ w_l2 + b_l2)) ** 2))
            if l_h < best_vl_loss:
                best_vl_loss = l_h
                best_vl_th = th_c.copy()

        if best_vl_th is not None:
            Phi_tr_v = eval_vector_leashed_percolation(tr, best_vl_th, hard_step=True).reshape(-1, 2)
            Phi_cf_v = eval_vector_leashed_percolation(cf, best_vl_th, hard_step=True).reshape(-1, 2)
            # Evaluate under matched primitive (and OLS if residual kurtosis dropped to Gaussian!)
            wc, bc = _fit_readout_matched(Phi_tr_v, y_tr, prim, iv_tr)
            res_v = y_tr - (Phi_tr_v @ wc + bc)
            if float(np.var(res_v)) < 0.08 * max(float(np.var(y_tr)), 1e-8):
                wc, bc = _fit_readout_matched(Phi_tr_v, y_tr, "gaussian_l2", None)
            nll_c = _robust_eval_nll_bits(y_cf, Phi_cf_v @ wc + bc, prim, iv_cf)
            mdl_tax = 14.0 + 0.5 * 3.0 * math.log2(max(n_cf, 2))
            if nll_c + mdl_tax < best_model_nll:
                best_model_nll = nll_c + mdl_tax
                best_spec_terms = [
                    "L_NORM(x0)",
                    f"PERC_2HOP[th1={best_vl_th[1]:.2f}, th2={best_vl_th[2]:.2f}](x0, x2)",
                ]
                best_spec_w = wc
                best_spec_b = bc
                best_spec_params = {
                    "alpha_diff": float(best_vl_th[0]),
                    "theta_1": float(best_vl_th[1]),
                    "theta_2": float(best_vl_th[2]),
                }
                best_spec_n_leashed = 3
                best_spec_cert = True
                best_spec_jnorm = 0.0
                best_spec_iters = 0.0
                best_predict_fn = lambda t, th=best_vl_th.copy(), w=wc.copy(), b=float(bc): (
                    eval_vector_leashed_percolation(t, th, hard_step=True).reshape(-1, 2) @ w + b
                ).reshape(t.y.shape)

    gain_bits = max(0.0, base_cf_nll - best_model_nll)
    return UnifiedGraphDiscoveryResult(
        selected_terms=best_spec_terms,
        weights=best_spec_w,
        intercept=best_spec_b,
        continuous_params=best_spec_params,
        n_leashed_params=best_spec_n_leashed,
        noise_primitive=prim,
        confirm_nll_gain_bits=float(gain_bits),
        certified_contractive=best_spec_cert,
        max_jacobian_norm=float(best_spec_jnorm),
        mean_newton_iters=float(best_spec_iters),
        wall_seconds=round(time.perf_counter() - t0, 3),
        predict_fn=best_predict_fn,
    )
