"""Function-Space Cross-Replica Differential & Functional ANOVA Operators (`san.fhs.operators`).

Operates strictly in FUNCTION SPACE, making it 100% invariant to:
  - neuron permutations and rescalings,
  - differing hidden widths, depths, activations, and skip-connection topologies,
  - heterogeneous model families (MLPs, ResNets, splines, symbolic graphs, trees).

Core noise-subtracted functional operators:
  1. **FHS Gradient Cross-Covariance (`M_grad`)** — noise-subtracted Active Subspace operator:
         M_grad = (1 / (R(R-1))) sum_{r != s} E_{x ~ mu}[ grad g_r(x) grad g_s(x)^T ].
     Unlike single-model Active Subspaces E[grad g grad g^T] (which adds the positive-definite
     gradient noise hypersphere E[grad eta grad eta^T]), cross-replica inner products cancel
     the gradient noise hypersphere in expectation! Negative eigenvalues and replica-difference
     eigenvalues calibrate the exact operator noise shell `tau_eig`, revealing:
       - reproducible intrinsic dimension `k_hat`,
       - oblique active subspace basis `U_k` (invariant to coordinate rotations!),
       - per-variable reproducible gradient sensitivity.
  2. **FHS Hessian Cross-Covariance (`M_hess`)** — noise-subtracted interaction detector:
         M_hess(j, k) = (1 / (R(R-1))) sum_{r != s} E_mu[ d^2 g_r/(dx_j dx_k) * d^2 g_s/(dx_j dx_k) ].
     Isolates pure 2-way interactions (XOR, products, bilinear terms) even when all 1st-order
     main effects are identically zero!
  3. **Model-Agnostic Cross-Replica Functional ANOVA (Sobol / Hoeffding)**:
     Derivative-free paired-probe coordinate substitution measuring reproducible 1st-order
     main effects and 2nd-order interactions for arbitrary black-box predictors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple
import numpy as np


def _eval_predictor(model: Any, X: np.ndarray) -> np.ndarray:
    """Evaluate a PyTorch nn.Module, SAN Predictor, or plain callable to 1D float64 array."""
    if hasattr(model, "eval") and hasattr(model, "parameters"):
        import torch

        model.eval()
        with torch.no_grad():
            xt = torch.as_tensor(X, dtype=torch.float32)
            out = model(xt)
            if isinstance(out, tuple):
                out = out[0]
            return out.detach().cpu().numpy().astype(np.float64).ravel()
    if hasattr(model, "predict"):
        out = model.predict(X)
        if hasattr(out, "y_hat"):
            out = out.y_hat
        return np.asarray(out, dtype=np.float64).ravel()
    return np.asarray(model(X), dtype=np.float64).ravel()


def compute_model_gradients(
    model: Any,
    X_probe: np.ndarray,
    fd_eps: float = 1e-3,
) -> np.ndarray:
    """Compute exact input gradients `J(x) = grad_x g(x)` of shape `(M, d)`.

    Uses exact PyTorch autograd when `model` is a `torch.nn.Module`, or vectorized
    central finite differences for arbitrary callables / symbolic graphs / trees.
    """
    X = np.asarray(X_probe, dtype=np.float64)
    M, d = X.shape
    if hasattr(model, "eval") and hasattr(model, "parameters"):
        import torch

        model.eval()
        xt = torch.tensor(X, dtype=torch.float32, requires_grad=True)
        out = model(xt)
        if isinstance(out, tuple):
            out = out[0]
        s = out.reshape(-1).sum()
        (grad,) = torch.autograd.grad(s, xt, create_graph=False)
        return grad.detach().cpu().numpy().astype(np.float64)

    # Vectorized central finite differences
    J = np.zeros((M, d), dtype=np.float64)
    for j in range(d):
        Xp = X.copy()
        Xm = X.copy()
        Xp[:, j] += fd_eps
        Xm[:, j] -= fd_eps
        J[:, j] = (_eval_predictor(model, Xp) - _eval_predictor(model, Xm)) / (2.0 * fd_eps)
    return J


def compute_replica_gradients(
    models: Sequence[Any],
    X_probe: np.ndarray,
    fd_eps: float = 1e-3,
) -> np.ndarray:
    """Compute gradients for all R replicas -> array of shape `(R, M, d)`."""
    return np.stack([compute_model_gradients(m, X_probe, fd_eps=fd_eps) for m in models], axis=0)


@dataclass
class FHSGradientOperatorResult:
    """Noise-subtracted cross-replica Active Subspace & variable sensitivity."""

    M_grad: np.ndarray            # (d, d) symmetrized reproducible gradient cross-covariance
    M_noise: np.ndarray           # (d, d) gradient noise covariance
    eigenvalues: np.ndarray       # (d,) descending eigenvalues of M_grad
    eigenvectors: np.ndarray      # (d, d) columns are eigenvectors of M_grad
    tau_eig: float                # calibrated eigenvalue noise shell
    reproducible_dim: int         # number of eigenvalues > tau_eig
    active_basis: np.ndarray      # (d, k_hat) orthonormal basis of reproducible subspace
    var_signal_sq: np.ndarray     # (d,) diagonal of M_grad (per-feature reproducible grad^2)
    var_noise_sq: np.ndarray      # (d,) diagonal of M_noise
    var_tau: np.ndarray           # (d,) per-feature gradient noise shell
    active_vars: List[int]        # indices j where var_signal_sq[j] > var_tau[j]


def fhs_gradient_cross_covariance(
    grads: Any,
    replica_weights: Optional[Any] = None,
    probe_weights: Optional[Any] = None,
    alpha: float = 0.05,
    max_rank: Optional[int] = None,
) -> FHSGradientOperatorResult:
    """Noise-subtracted cross-replica gradient Gram operator `M_grad`.

    Given `grads` of shape `(R, M, d)`:
      M_grad = (1 / (1 - sum_r w_r^2)) * (J_bar^T W J_bar - sum_r w_r^2 J_r^T W J_r)
             = sum_{r != s} w_r w_s (J_r^T W J_s) / (1 - sum_r w_r^2)
    Symmetrized as `0.5 * (M_grad + M_grad.T)`, where `W = diag(pw)` with `sum(pw) = 1`.

    Key property:
      Any coordinate or oblique direction carrying only replica-specific noise has
      E[lambda] = 0, with symmetric fluctuations bounded by the negative-eigenvalue mirror
      `|lambda_min|` AND the replica-difference noise operator `M_noise`.
    """
    G = np.asarray(grads, dtype=np.float64)
    if G.ndim != 3 or G.shape[0] < 2:
        raise ValueError(f"grads must have shape (R >= 2, M, d), got {G.shape}")
    R, M, d = G.shape

    if replica_weights is None:
        w = np.full(R, 1.0 / float(R), dtype=np.float64)
    else:
        w = np.asarray(replica_weights, dtype=np.float64).ravel()
        w = w / max(float(np.sum(w)), 1e-15)

    if probe_weights is None:
        pw = np.full(M, 1.0 / float(M), dtype=np.float64)
    else:
        pw = np.asarray(probe_weights, dtype=np.float64).ravel()
        if len(pw) != M:
            raise ValueError(f"probe_weights length {len(pw)} != M={M}")
        pw = np.maximum(pw, 0.0)
        pw = pw / max(float(np.sum(pw)), 1e-15)
    sqrt_pw = np.sqrt(pw)[:, None]

    sum_w2 = float(np.sum(w * w))
    denom = max(1.0 - sum_w2, 1e-15)
    r_eff = 1.0 / max(sum_w2, 1e-15)

    J_bar = np.tensordot(w, G, axes=([0], [0]))  # (M, d)
    J_bar_w = J_bar * sqrt_pw
    M_bar = J_bar_w.T @ J_bar_w

    M_diag_sum = np.zeros((d, d), dtype=np.float64)
    M_noise = np.zeros((d, d), dtype=np.float64)
    for r in range(R):
        Jr_w = G[r] * sqrt_pw
        M_diag_sum += (w[r] ** 2) * (Jr_w.T @ Jr_w)
        Dr_w = (G[r] - J_bar) * sqrt_pw
        M_noise += w[r] * (Dr_w.T @ Dr_w)

    M_grad = (M_bar - M_diag_sum) / denom
    M_grad = 0.5 * (M_grad + M_grad.T)
    M_noise = M_noise / denom
    M_noise = 0.5 * (M_noise + M_noise.T)

    # Eigendecomposition sorted descending
    vals, vecs = np.linalg.eigh(M_grad)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    # Calibrate ANISOTROPIC noise shell per eigenvector v_k using the true noise ellipsoid
    # v_k^T M_noise v_k + median coordinate noise (NOT median(eigvalsh(M_noise)), which is 0
    # whenever ambient d > R - 1 due to rank deficiency of M_noise, and NEVER lambda_max(M_noise),
    # which would let a single orthogonal confounder swallow low-noise causal directions!).
    noise_coord_med = float(np.median(np.maximum(np.diag(M_noise), 0.0)))
    z_d = math.sqrt(2.0 * math.log(max(2.0 * float(d) / max(alpha, 1e-9), 2.0)))
    f_scale = (z_d * z_d) / max(r_eff, 1.0)
    # Marchenko-Pastur spectral factor (1 + sqrt(d)/R_eff) accounts for adaptive eigenvector search in R^d
    mp_factor = 1.0 + math.sqrt(float(d)) / max(r_eff, 1.0)
    tau_base = max(noise_coord_med * f_scale * mp_factor, 1e-10)
    # Trim the most negative eigenvalue if it is an outlier confounder
    neg_eigs = np.sort(-vals[vals < 0.0])
    neg_ref = float(neg_eigs[-2]) if len(neg_eigs) >= 2 else (float(neg_eigs[0]) if len(neg_eigs) == 1 else 0.0)
    tau_eig = max(tau_base, min(neg_ref * 1.25, 2.5 * tau_base))

    # Per-eigenvector anisotropic SNR check using exact F-scaling: lambda_k > (z_d^2 / R_eff) * (v_k^T M_noise v_k)
    k_hat = 0
    for k in range(d):
        vk = vecs[:, k]
        vn_k = max(0.0, float(vk @ M_noise @ vk))
        dir_floor = max(tau_eig, f_scale * vn_k)
        if vals[k] > dir_floor:
            k_hat += 1
        else:
            break
    if max_rank is not None:
        k_hat = min(k_hat, int(max_rank))

    active_basis = vecs[:, :k_hat]

    # Per-variable diagonal sensitivity (exact anisotropic replica-level F-scale, Theorem 4b safe)
    var_s2 = np.diag(M_grad).copy()
    var_n2 = np.maximum(np.diag(M_noise), 1e-15)
    var_se = f_scale * var_n2
    neg_diags = np.sort(-var_s2[var_s2 < 0.0])
    neg_ref = float(neg_diags[-2]) if len(neg_diags) >= 2 else (float(neg_diags[0]) if len(neg_diags) == 1 else 0.0)
    neg_var_mirror = min(neg_ref * 1.25, 2.0 * float(np.median(var_se)))
    var_tau = np.maximum(np.maximum(var_se, neg_var_mirror), 1e-10)
    active_vars = [int(j) for j in range(d) if var_s2[j] > var_tau[j]]

    return FHSGradientOperatorResult(
        M_grad=M_grad,
        M_noise=M_noise,
        eigenvalues=vals,
        eigenvectors=vecs,
        tau_eig=float(tau_eig),
        reproducible_dim=int(k_hat),
        active_basis=active_basis,
        var_signal_sq=var_s2,
        var_noise_sq=var_n2,
        var_tau=var_tau,
        active_vars=active_vars,
    )


@dataclass
class FHSHessianOperatorResult:
    """Noise-subtracted cross-replica 2nd-order interaction operator."""

    dims: List[int]
    M_hess: np.ndarray        # (k, k) reproducible cross-replica squared mixed derivative
    M_hess_noise: np.ndarray  # (k, k) noise energy of mixed derivatives
    tau_hess: float
    active_pairs: List[Tuple[int, int, float]]  # (dim_i, dim_j, reproducible_hess_sq)


def fhs_hessian_cross_covariance(
    models: Sequence[Any],
    X_probe: np.ndarray,
    active_dims: Optional[Sequence[int]] = None,
    fd_eps: float = 0.05,
    alpha: float = 0.05,
    max_probes: int = 256,
) -> FHSHessianOperatorResult:
    """Compute noise-subtracted cross-replica mixed 2nd derivatives (Hessian FHS).

    For each pair `(j, k)` among `active_dims`:
      H_r(x; j, k) = [g_r(x + h e_j + h e_k) - g_r(x + h e_j - h e_k)
                    - g_r(x - h e_j + h e_k) + g_r(x - h e_j - h e_k)] / (4 h^2)
    (and diagonal 2nd derivative `(g(x+he) - 2g(x) + g(x-he))/h^2` when `j == k`).

    Evaluates cross-replica inner product:
      M_hess(j, k) = (1 / (R(R-1))) sum_{r != s} E_mu[ H_r(x; j, k) * H_s(x; j, k) ].

    Using finite step `fd_eps = 0.05` intentionally acts as a smooth mesoscale interaction
    filter (works even for ReLU networks where exact pointwise 2nd derivatives vanish a.e.!).
    """
    X = np.asarray(X_probe, dtype=np.float64)
    M_full, d = X.shape
    M = min(M_full, int(max_probes))
    X_sub = X[:M]
    R = len(models)
    if R < 2:
        raise ValueError("Need at least 2 replicas for Hessian FHS")

    dims = list(range(d)) if active_dims is None else [int(j) for j in active_dims]
    k = len(dims)
    M_hess = np.zeros((k, k), dtype=np.float64)
    M_noise = np.zeros((k, k), dtype=np.float64)
    if k == 0:
        return FHSHessianOperatorResult(dims=[], M_hess=M_hess, M_hess_noise=M_noise, tau_hess=0.0, active_pairs=[])

    # Base evaluations for diagonal 2nd derivatives
    base_evals = np.stack([_eval_predictor(m, X_sub) for m in models], axis=0)  # (R, M)

    # Diagonal 2nd derivatives (curvature / nonlinearity of single variables)
    for a, j in enumerate(dims):
        Xp = X_sub.copy(); Xp[:, j] += fd_eps
        Xm = X_sub.copy(); Xm[:, j] -= fd_eps
        H_vals = np.empty((R, M), dtype=np.float64)
        for r, m in enumerate(models):
            H_vals[r] = (_eval_predictor(m, Xp) - 2.0 * base_evals[r] + _eval_predictor(m, Xm)) / (fd_eps ** 2)
        h_bar = np.mean(H_vals, axis=0)
        s2 = (float(np.mean(h_bar ** 2)) - float(np.mean(H_vals ** 2)) / float(R)) * (float(R) / float(R - 1))
        n2 = float(np.sum((H_vals - h_bar[None, :]) ** 2)) / float((R - 1) * M)
        M_hess[a, a] = s2
        M_noise[a, a] = n2

    # Off-diagonal mixed 2nd derivatives (pure pairwise interactions!)
    for a in range(k):
        j = dims[a]
        for b in range(a + 1, k):
            l = dims[b]
            Xpp = X_sub.copy(); Xpp[:, j] += fd_eps; Xpp[:, l] += fd_eps
            Xpm = X_sub.copy(); Xpm[:, j] += fd_eps; Xpm[:, l] -= fd_eps
            Xmp = X_sub.copy(); Xmp[:, j] -= fd_eps; Xmp[:, l] += fd_eps
            Xmm = X_sub.copy(); Xmm[:, j] -= fd_eps; Xmm[:, l] -= fd_eps
            H_vals = np.empty((R, M), dtype=np.float64)
            for r, m in enumerate(models):
                H_vals[r] = (
                    _eval_predictor(m, Xpp)
                    - _eval_predictor(m, Xpm)
                    - _eval_predictor(m, Xmp)
                    + _eval_predictor(m, Xmm)
                ) / (4.0 * fd_eps * fd_eps)
            h_bar = np.mean(H_vals, axis=0)
            s2 = (float(np.mean(h_bar ** 2)) - float(np.mean(H_vals ** 2)) / float(R)) * (float(R) / float(R - 1))
            n2 = float(np.sum((H_vals - h_bar[None, :]) ** 2)) / float((R - 1) * M)
            M_hess[a, b] = M_hess[b, a] = s2
            M_noise[a, b] = M_noise[b, a] = n2

    # Calibrate interaction noise shell from off-diagonal entries (replica-level, F08/F35 safe)
    n_pairs = max(1, k * (k - 1) // 2)
    off_vals = [M_hess[a, b] for a in range(k) for b in range(a + 1, k)]
    neg_mirror = max(0.0, -min(off_vals)) * 1.25 if off_vals else 0.0
    z_p = math.sqrt(2.0 * math.log(max(2.0 * float(n_pairs) / max(alpha, 1e-9), 2.0)))
    pair_factor = math.sqrt(2.0 / max(float(R * (R - 1)), 1.0))
    tau_hess = max(neg_mirror, 1e-8)

    active_pairs: List[Tuple[int, int, float]] = []
    for a in range(k):
        for b in range(a + 1, k):
            local_tau = max(tau_hess, 0.85 * z_p * pair_factor * M_noise[a, b])
            if M_hess[a, b] > local_tau:
                active_pairs.append((dims[a], dims[b], float(M_hess[a, b])))
    active_pairs.sort(key=lambda t: t[2], reverse=True)

    return FHSHessianOperatorResult(
        dims=dims,
        M_hess=M_hess,
        M_hess_noise=M_noise,
        tau_hess=float(tau_hess),
        active_pairs=active_pairs,
    )


def fhs_functional_anova_main(
    models: Sequence[Any],
    X_probe: np.ndarray,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Derivative-free cross-replica 1st-order Sobol / Hoeffding total sensitivity.

    Uses Saltelli / Jansen paired-probe coordinate resampling:
      For each coordinate j, construct X^{(j)} equal to X_A except column j replaced by X_B[:, j].
      Difference delta_r^{(j)}(x) = (g_r(X_A) - g_r(X^{(j)})) / sqrt(2) captures total
      contribution of variable j (including its interactions!).
      Cross-replica inner product E[<delta_r^{(j)}, delta_s^{(j)}>] subtracts sampling noise!
    """
    X = np.asarray(X_probe, dtype=np.float64)
    M, d = X.shape
    R = len(models)
    half = M // 2
    XA = X[:half]
    XB = X[half : 2 * half]
    gA = np.stack([_eval_predictor(m, XA) for m in models], axis=0)  # (R, half)

    s2_total = np.zeros(d, dtype=np.float64)
    n2_total = np.zeros(d, dtype=np.float64)
    for j in range(d):
        Xj = XA.copy()
        Xj[:, j] = XB[:, j]
        gXj = np.stack([_eval_predictor(m, Xj) for m in models], axis=0)
        D = (gA - gXj) / math.sqrt(2.0)  # (R, half)
        d_bar = np.mean(D, axis=0)
        s2_total[j] = (float(np.mean(d_bar ** 2)) - float(np.mean(D ** 2)) / float(R)) * (float(R) / float(R - 1))
        n2_total[j] = float(np.sum((D - d_bar[None, :]) ** 2)) / float((R - 1) * half)

    return {"total_signal_sq": s2_total, "total_noise_sq": n2_total}
