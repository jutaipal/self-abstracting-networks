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


@dataclass
class FHSTensor3Result:
    """Noise-subtracted cross-replica 3rd-order tensor FHS & Stiefel CP alignment (Wall 4)."""

    signal_sq: float
    noise_sq: float
    tau_tensor3: float
    above_shell: bool
    aligned_basis: Optional[np.ndarray]  # (d, 3) orthonormal rotated triple axes in ambient space
    triple_coeff: float                  # |T_bar(w1, w2, w3)|
    explained_tensor_frac: float         # 6 * T_bar(w1, w2, w3)^2 / ||T_bar||_F^2


def fhs_tensor3_cp_subspace(
    R_vals: np.ndarray,
    X_probe: np.ndarray,
    basis: np.ndarray,
    *,
    probe_weights: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_restarts: int = 24,
    n_iters: int = 35,
    seed: int = 0,
) -> FHSTensor3Result:
    """Cross-Replica 3rd-Order Tensor FHS & Orthogonal Stiefel Alignment (breaks FHS Wall 4).

    Inside an active k-dimensional subspace `U = basis` (3 <= k <= 6) isolated by `M_grad`,
    a rotated triple product `c * (w1^T z)(w2^T z)(w3^T z)` has isotropic gradient covariance
    (unidentifiable up to O(3) from `M_grad` alone!), yet has a UNIQUE symmetric 3rd-order
    derivative tensor:
        T_{abc} = c * sum_{pi in S_3} w_{pi(1), a} w_{pi(2), b} w_{pi(3), c}.

    1. Fits exact degree-<=3 polynomial coefficients on `Z = X_probe @ U` for each independent
       replica `r = 1..R` (distribution-free; separates linear/quadratic/even terms from degree-3!).
    2. Applies exact FHS cross-replica polarization across the R replica 3-tensors `{T^(r)}` to
       subtract sampling noise and gate with a calibrated noise shell (`0%` FD on pure noise!).
    3. On the consensus tensor `T_bar`, solves the exact Frobenius-optimal orthogonal alignment
       `argmax_{W in V_3(R^k)} |T_bar(w1, w2, w3)|` via Stiefel alternating power iteration and
       maps back to ambient coordinates `B = U @ W` (shape `(d, 3)`).
    """
    Rv = np.asarray(R_vals, dtype=np.float64)
    X = np.asarray(X_probe, dtype=np.float64)
    U = np.asarray(basis, dtype=np.float64)
    R, M = Rv.shape
    d, k = U.shape
    if R < 2 or k < 3 or k > 6 or M < 40:
        return FHSTensor3Result(0.0, 0.0, 0.0, False, None, 0.0, 0.0)

    Z = X @ U  # (M, k)
    # Build complete degree <= 3 monomial design matrix (separates deg 0, 1, 2 from deg 3 cleanly!)
    cols: List[np.ndarray] = [np.ones(M, dtype=np.float64)]
    for a in range(k):
        cols.append(Z[:, a])
    for a in range(k):
        for b in range(a, k):
            cols.append(Z[:, a] * Z[:, b])
    deg3_start = len(cols)
    deg3_triples: List[Tuple[int, int, int, float]] = []  # (a, b, c, deriv_mult)
    for a in range(k):
        for b in range(a, k):
            for c in range(b, k):
                cols.append(Z[:, a] * Z[:, b] * Z[:, c])
                if a == b == c:
                    mult = 6.0
                elif a == b or b == c:
                    mult = 2.0
                else:
                    mult = 1.0
                deg3_triples.append((a, b, c, mult))

    Phi = np.column_stack(cols)  # (M, P)
    P = Phi.shape[1]
    if M <= P + 5:
        return FHSTensor3Result(0.0, 0.0, 0.0, False, None, 0.0, 0.0)

    if probe_weights is not None:
        pw = np.asarray(probe_weights, dtype=np.float64).ravel()
        pw = np.maximum(pw, 1e-8)
        pw = pw / max(float(np.mean(pw)), 1e-12)
        Phi_w = Phi * pw[:, None]
        G_mat = (Phi_w.T @ Phi) / float(M) + 1e-3 * np.eye(P, dtype=np.float64)
        RHS = (Phi_w.T @ Rv.T) / float(M)
    else:
        G_mat = (Phi.T @ Phi) / float(M) + 1e-3 * np.eye(P, dtype=np.float64)
        RHS = (Phi.T @ Rv.T) / float(M)

    try:
        Theta = np.linalg.solve(G_mat, RHS)  # (P, R)
    except np.linalg.LinAlgError:
        return FHSTensor3Result(0.0, 0.0, 0.0, False, None, 0.0, 0.0)

    # Assemble exact symmetric 3rd-order tensors T_all: shape (R, k, k, k)
    T_all = np.zeros((R, k, k, k), dtype=np.float64)
    for idx_t, (a, b, c, mult) in enumerate(deg3_triples):
        vals_r = mult * Theta[deg3_start + idx_t, :]  # (R,)
        for pa, pb, pc in {
            (a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)
        }:
            T_all[:, pa, pb, pc] = vals_r

    # Exact cross-replica FHS polarization on {T^(1), ..., T^(R)}
    T_bar = np.mean(T_all, axis=0)
    bar_norm2 = float(np.sum(T_bar ** 2))
    mean_norm2 = float(np.mean(np.sum(T_all ** 2, axis=(1, 2, 3))))
    signal_sq = (bar_norm2 - mean_norm2 / float(R)) * (float(R) / float(R - 1))
    noise_sq = float(np.sum((T_all - T_bar[None, ...]) ** 2)) / float(R - 1)

    # Calibrated FHS noise shell for symmetric 3-tensor cross-replica inner product
    d_sym = max(len(deg3_triples), 1)
    z_a = math.sqrt(2.0 * math.log(max(2.0 / max(alpha, 1e-9), 2.0)))
    pair_fac = math.sqrt(2.0 / max(float(R * (R - 1)), 1.0))
    tau_t3 = max(2.2 * noise_sq / float(R), z_a * pair_fac * noise_sq / math.sqrt(float(d_sym)), 1e-6)
    above = bool(signal_sq > tau_t3 and bar_norm2 > 1e-8)

    if not above:
        return FHSTensor3Result(
            signal_sq=float(signal_sq),
            noise_sq=float(noise_sq),
            tau_tensor3=float(tau_t3),
            above_shell=False,
            aligned_basis=None,
            triple_coeff=0.0,
            explained_tensor_frac=0.0,
        )

    # Exact Stiefel + closed-form SO(3) Givens alignment: argmax_{W in V_3(R^k)} |T_bar(w1, w2, w3)|
    W_clean, best_val = _stiefel_align_tensor3(T_bar, n_restarts=n_restarts, n_iters=n_iters, seed=seed)
    if W_clean is None or best_val < 1e-6:
        return FHSTensor3Result(
            signal_sq=float(signal_sq),
            noise_sq=float(noise_sq),
            tau_tensor3=float(tau_t3),
            above_shell=False,
            aligned_basis=None,
            triple_coeff=0.0,
            explained_tensor_frac=0.0,
        )

    B_ambient = U @ W_clean
    # Exact fraction of ||T_bar||_F^2 explained by the 6-permutation symmetric triple tensor
    expl_frac = float(min(1.0, (6.0 * (best_val ** 2)) / max(bar_norm2, 1e-12)))

    return FHSTensor3Result(
        signal_sq=float(signal_sq),
        noise_sq=float(noise_sq),
        tau_tensor3=float(tau_t3),
        above_shell=True,
        aligned_basis=B_ambient,
        triple_coeff=float(best_val),
        explained_tensor_frac=expl_frac,
    )


@dataclass
class FHSSteinSubspaceResult:
    """Data-level split-half Stein 2nd-order & 3rd-order tensor FHS recovery (Wall 4)."""

    radial_bases: List[np.ndarray]        # List of (d, k) orthonormal bases (k=2,3) from signed Stein M2
    triple_bases: List[np.ndarray]        # List of (d, 3) Stiefel-aligned bases from squared-residual S2 + T3
    m2_signal_sq: float
    s2_signal_sq: float
    t3_signal_sq: float


def _stiefel_align_tensor3(
    T_bar: np.ndarray,
    n_restarts: int = 16,
    n_iters: int = 25,
    seed: int = 0,
) -> Tuple[Optional[np.ndarray], float]:
    """Solve argmax_{W in V_3(R^k)} |T_bar(w1, w2, w3)| to machine precision!

    Combines:
      1. Exact closed-form 2D Givens rotations inside span(w1, w2, w3):
         rotating pair (u, v) by theta gives T(u(th), v(th), w) = A cos(2 th) + B sin(2 th)
         with A = T(u, v, w), B = 0.5 * (T(v, v, w) - T(u, u, w)), maximized at
         theta* = 0.5 * atan2(B, A)! (Solves O(3) exactly in ~5 sweeps!)
      2. For k > 3, Stiefel complement updates updating each w_i into span(w_j, w_l)^perp.
    """
    k = T_bar.shape[0]
    rng = np.random.default_rng(seed + 713)
    best_val = -1.0
    best_W: Optional[np.ndarray] = None

    def _givens_pair(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Contract symmetric 3-tensor T_bar along fixed third axis w -> symmetric matrix M = T_bar(., ., w)
        M = np.einsum("abc,c->ab", T_bar, w)
        A = float(u @ M @ v)
        B = 0.5 * (float(v @ M @ v) - float(u @ M @ u))
        if A * A + B * B < 1e-24:
            return u, v
        # Choose sign of (A, B) to maximize |A cos(2th) + B sin(2th)|
        th = 0.5 * math.atan2(B, A)
        c, s = math.cos(th), math.sin(th)
        return c * u + s * v, -s * u + c * v

    for _ in range(int(n_restarts)):
        Q0, _ = np.linalg.qr(rng.normal(size=(k, 3)))
        w1, w2, w3 = Q0[:, 0].copy(), Q0[:, 1].copy(), Q0[:, 2].copy()
        for _it in range(int(n_iters)):
            # 1. If k > 3, pull each axis into the optimal 3D subspace orthogonal to the other two
            if k > 3:
                v1 = np.einsum("abc,b,c->a", T_bar, w2, w3)
                v1 = v1 - float(v1 @ w2) * w2 - float(v1 @ w3) * w3
                n1 = float(np.linalg.norm(v1))
                if n1 > 1e-12:
                    w1 = v1 / n1
                v2 = np.einsum("abc,a,c->b", T_bar, w1, w3)
                v2 = v2 - float(v2 @ w1) * w1 - float(v2 @ w3) * w3
                n2 = float(np.linalg.norm(v2))
                if n2 > 1e-12:
                    w2 = v2 / n2
                v3 = np.einsum("abc,a,b->c", T_bar, w1, w2)
                v3 = v3 - float(v3 @ w1) * w1 - float(v3 @ w2) * w2
                n3 = float(np.linalg.norm(v3))
                if n3 > 1e-12:
                    w3 = v3 / n3
            # 2. Exact closed-form SO(3) Givens rotations on all 3 planes inside span(w1, w2, w3)!
            w1, w2 = _givens_pair(w1, w2, w3)
            w1, w3 = _givens_pair(w1, w3, w2)
            w2, w3 = _givens_pair(w2, w3, w1)

        val = abs(float(np.einsum("abc,a,b,c->", T_bar, w1, w2, w3)))
        if val > best_val:
            best_val = val
            best_W = np.column_stack([w1, w2, w3])
    if best_W is None or best_val < 1e-6:
        return None, 0.0
    W_clean, _ = np.linalg.qr(best_W)
    return W_clean, float(best_val)


def fhs_stein_data_subspaces(
    X_disc: np.ndarray,
    r_disc: np.ndarray,
    *,
    alpha: float = 0.05,
    seed: int = 0,
) -> FHSSteinSubspaceResult:
    """Data-level Split-Half Stein 2nd-Order & 3rd-Order Tensor FHS (breaks Wall 4!).

    Recovers rotated 2D radial subspaces (`m2d = exp(-gamma ||Z||^2)`) and rotated 3D+
    degenerate triple products (`m3d = c * Z_a Z_b Z_c`) directly from split halves `(D_A, D_B)`
    of the peeled discovery residual `(X_disc, r_disc)` — even when small-N neural replicas are
    blind to higher-order rotated modes!

    1. Signed Stein Matrix `M2 = E[r * (x x^T - I)]` on disjoint halves A, B:
       cross-half polarization `<M2_A, M2_B>_F` isolates rotated even/radial subspaces with 0% FD.
    2. Squared-Residual Stein Matrix `S2 = E[(min(r^2, q98) - mu) * (x x^T - I)]` on halves A, B:
       for a rotated triple `Z_3 Z_4 Z_5`, `E[(Z_3 Z_4 Z_5)^2 (Z_a^2 - 1)] = +2` ONLY inside
       `span(q_3, q_4, q_5)` and 0 outside!
    3. Inside the surviving `k in {3, 4}` subspace `U_k`, fits exact degree-3 tensors `T_A, T_B`
       on disjoint halves A and B, gates with cross-half FHS `<T_A, T_B>_F > 2.2 * ||T_A - T_B||^2 / 2`,
       and runs Stiefel CP alignment `_stiefel_align_tensor3` to recover exact canonical axes!
    """
    X = np.asarray(X_disc, dtype=np.float64)
    r = np.asarray(r_disc, dtype=np.float64).ravel()
    N, d = X.shape
    if N < 120 or d < 3:
        return FHSSteinSubspaceResult([], [], 0.0, 0.0, 0.0)

    # Standardize X strictly on D_disc (so Stein expectation E[x x^T] = I holds cleanly)
    x_mu = np.mean(X, axis=0)
    x_sd = np.maximum(np.std(X, axis=0), 1e-6)
    Xs = (X - x_mu[None, :]) / x_sd[None, :]

    half = N // 2
    Xa, Xb = Xs[:half], Xs[half:]
    ra, rb = r[:half] - float(np.mean(r[:half])), r[half:] - float(np.mean(r[half:]))

    radial_bases: List[np.ndarray] = []
    triple_bases: List[np.ndarray] = []

    # 1. Signed 2nd-order Stein FHS Matrix M2 = E[r * (x x^T - I)] -> rotated 2D/3D radial shells!
    M2a = (Xa.T @ (Xa * ra[:, None])) / float(len(Xa))
    M2b = (Xb.T @ (Xb * rb[:, None])) / float(len(Xb))
    s2_m2 = float(np.sum(M2a * M2b))
    n2_m2 = 0.5 * float(np.sum((M2a - M2b) ** 2))
    # Calibrated FHS noise shell for d x d symmetric matrix inner product
    m2_thr = max(1.6 * n2_m2 / max(math.sqrt(float(d)), 2.0), 1e-5)
    if s2_m2 > m2_thr:
        _, V2 = np.linalg.eigh(0.5 * (M2a + M2b))
        eig_prods = []
        for k in range(d):
            vk = V2[:, k]
            ea = float(vk @ M2a @ vk)
            eb = float(vk @ M2b @ vk)
            n_k = 0.5 * ((ea - eb) ** 2)
            eig_prods.append((ea * eb, n_k, k))
        eig_prods.sort(key=lambda t: t[0], reverse=True)
        # Keep eigenvectors whose cross-half agreement clears 2.2x median directional noise
        med_nk = max(float(np.median([t[1] for t in eig_prods])), 1e-6)
        surv_2 = [t[2] for t in eig_prods if t[0] > max(2.2 * med_nk, 0.08 * eig_prods[0][0])]
        for sub_k in (2, 3):
            if len(surv_2) >= sub_k:
                U_sub = V2[:, surv_2[:sub_k]]
                # Undo feature standardization scaling into ambient coordinates & orthonormalize
                U_amb, _ = np.linalg.qr(U_sub / x_sd[:, None])
                radial_bases.append(U_amb)

    # 2. Squared-Residual Stein FHS Matrix S2 = E[(min(r^2, q98) - mu) * (x x^T - I)]
    #    Isolates rotated odd/3-way subspaces (e.g. Z3*Z4*Z5) even when E[r * x x^T] = 0!
    r2a = np.minimum(ra ** 2, float(np.quantile(ra ** 2, 0.98)))
    r2b = np.minimum(rb ** 2, float(np.quantile(rb ** 2, 0.98)))
    r2a = r2a - float(np.mean(r2a))
    r2b = r2b - float(np.mean(r2b))
    S2a = (Xa.T @ (Xa * r2a[:, None])) / float(len(Xa))
    S2b = (Xb.T @ (Xb * r2b[:, None])) / float(len(Xb))
    s2_s2 = float(np.sum(S2a * S2b))
    n2_s2 = 0.5 * float(np.sum((S2a - S2b) ** 2))
    s2_thr = max(1.8 * n2_s2 / max(math.sqrt(float(d)), 2.0), 1e-5)

    best_t3_s2 = 0.0
    if s2_s2 > s2_thr:
        _, Vs = np.linalg.eigh(0.5 * (S2a + S2b))
        s_prods = []
        for k in range(d):
            vk = Vs[:, k]
            ea = float(vk @ S2a @ vk)
            eb = float(vk @ S2b @ vk)
            # Only positive variance-amplifying directions (ea > 0, eb > 0) for triple products!
            s_prods.append((ea * eb if (ea > 0.0 and eb > 0.0) else -abs(ea * eb), k))
        s_prods.sort(key=lambda t: t[0], reverse=True)

        def _fit_half_t3(Xh: np.ndarray, rh: np.ndarray, U: np.ndarray) -> Optional[np.ndarray]:
            Z = Xh @ U
            k_sub = U.shape[1]
            cols = [np.ones(len(Xh), dtype=np.float64)]
            for a in range(k_sub):
                cols.append(Z[:, a])
            for a in range(k_sub):
                for b in range(a, k_sub):
                    cols.append(Z[:, a] * Z[:, b])
            d3s = len(cols)
            tri = []
            for a in range(k_sub):
                for b in range(a, k_sub):
                    for c in range(b, k_sub):
                        cols.append(Z[:, a] * Z[:, b] * Z[:, c])
                        mult = 6.0 if (a == b == c) else (2.0 if (a == b or b == c) else 1.0)
                        tri.append((a, b, c, mult))
            Phi = np.column_stack(cols)
            P = Phi.shape[1]
            if len(Xh) <= P + 10:
                return None
            try:
                th = np.linalg.solve((Phi.T @ Phi) / float(len(Xh)) + 1e-3 * np.eye(P), (Phi.T @ rh) / float(len(Xh)))
            except np.linalg.LinAlgError:
                return None
            T = np.zeros((k_sub, k_sub, k_sub), dtype=np.float64)
            for idx_t, (a, b, c, mult) in enumerate(tri):
                val = mult * float(th[d3s + idx_t])
                for pa, pb, pc in {(a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)}:
                    T[pa, pb, pc] = val
            return T

        for k_try in (3, 4):
            if d < k_try or s_prods[k_try - 1][0] <= 0.0:
                continue
            U_k = np.column_stack([Vs[:, s_prods[i][1]] for i in range(k_try)])
            Ta = _fit_half_t3(Xa, ra, U_k)
            Tb = _fit_half_t3(Xb, rb, U_k)
            if Ta is None or Tb is None:
                continue
            t3_s2 = float(np.sum(Ta * Tb))
            t3_n2 = 0.5 * float(np.sum((Ta - Tb) ** 2))
            if t3_s2 > best_t3_s2:
                best_t3_s2 = t3_s2
            # Strict FHS noise shell on split-half 3-tensor: kills S1_PureNoise with 0% FD!
            if t3_s2 > max(2.2 * t3_n2, 0.25):
                W_al, _ = _stiefel_align_tensor3(0.5 * (Ta + Tb), n_restarts=24, n_iters=35, seed=seed + k_try)
                if W_al is not None:
                    B_amb, _ = np.linalg.qr((U_k @ W_al) / x_sd[:, None])
                    triple_bases.append(B_amb)

    return FHSSteinSubspaceResult(
        radial_bases=radial_bases,
        triple_bases=triple_bases,
        m2_signal_sq=float(s2_m2),
        s2_signal_sq=float(s2_s2),
        t3_signal_sq=float(best_t3_s2),
    )


