"""Interpretable Generative Model P_M(X, Y), Operator Algebra, and 4-Way Uncertainty Decomposition.

Supports:
  - Prediction, conditional/joint sampling, Laplace parameter uncertainty, heteroscedastic
    aleatoric variance, and human-readable mechanistic equations.
  - Open operator invention, continuous parameter revision, specialization, composition,
    and MDL-gated simplification/pruning.
  - Explicit anti-copying / memorization audit comparing generated outputs against train vs dev.
  - Persistent `HypothesisPool` maintaining competing plausible explanations and computing
    the 4-way uncertainty decomposition:
      (1) aleatoric / measurement noise & intrinsic stochasticity,
      (2) parameter uncertainty,
      (3) structural uncertainty across competing hypotheses,
      (4) extrapolation / OOD uncertainty outside training support.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.mixture import GaussianMixture


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _softplus(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(z, -35.0, 35.0)
    return np.log1p(np.exp(-np.abs(z_c))) + np.maximum(z_c, 0.0)


@dataclass(frozen=True)
class OperatorTerm:
    """A compact, human-interpretable mathematical operator acting on input matrix X [N, D]."""

    kind: str
    vars: Tuple[int, ...]
    params: Tuple[float, ...] = ()
    provenance: str = "init"

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "linear":
            return X[:, self.vars[0]].astype(np.float64)
        if self.kind == "square":
            return (X[:, self.vars[0]] ** 2).astype(np.float64)
        if self.kind == "abs":
            return np.abs(X[:, self.vars[0]]).astype(np.float64)
        if self.kind == "tanh":
            scale = self.params[0] if self.params else 1.0
            shift = self.params[1] if len(self.params) > 1 else 0.0
            return np.tanh(scale * (X[:, self.vars[0]] - shift)).astype(np.float64)
        if self.kind == "sin":
            freq = self.params[0] if self.params else 2.0
            phase = self.params[1] if len(self.params) > 1 else 0.0
            return np.sin(freq * X[:, self.vars[0]] + phase).astype(np.float64)
        if self.kind == "cos":
            freq = self.params[0] if self.params else 2.0
            phase = self.params[1] if len(self.params) > 1 else 0.0
            return np.cos(freq * X[:, self.vars[0]] + phase).astype(np.float64)
        if self.kind == "sigmoid":
            slope = self.params[0] if self.params else 3.0
            shift = self.params[1] if len(self.params) > 1 else 0.0
            return _sigmoid(slope * (X[:, self.vars[0]] - shift)).astype(np.float64)
        if self.kind == "prod":
            return (X[:, self.vars[0]] * X[:, self.vars[1]]).astype(np.float64)
        if self.kind == "threshold_pair":
            # Smooth rare corner interaction: sigma(s*(x_i - c_i)) * sigma(s*(x_j - c_j))
            ci = self.params[0] if len(self.params) > 0 else 1.0
            cj = self.params[1] if len(self.params) > 1 else 1.0
            slope = self.params[2] if len(self.params) > 2 else 6.0
            si = self.params[3] if len(self.params) > 3 else 1.0
            sj = self.params[4] if len(self.params) > 4 else 1.0
            return (
                _sigmoid(slope * si * (X[:, self.vars[0]] - ci))
                * _sigmoid(slope * sj * (X[:, self.vars[1]] - cj))
            ).astype(np.float64)
        if self.kind == "bump":
            center = self.params[0] if len(self.params) > 0 else 0.0
            width = max(abs(self.params[1]) if len(self.params) > 1 else 1.0, 0.1)
            return np.exp(-0.5 * ((X[:, self.vars[0]] - center) / width) ** 2).astype(np.float64)
        if self.kind == "repression":
            # Shea-Ackers / steric mutual-exclusion repression: x_i / (1 + k * ReLU(x_j))
            k = max(self.params[0] if len(self.params) > 0 else 4.0, 0.1)
            xj_pos = np.maximum(X[:, self.vars[1]], 0.0)
            return (X[:, self.vars[0]] / (1.0 + k * xj_pos)).astype(np.float64)
        if self.kind == "triple_prod":
            return (X[:, self.vars[0]] * X[:, self.vars[1]] * X[:, self.vars[2]]).astype(np.float64)
        if self.kind == "and_not_triple":
            # 3-way combinatorial gate: ReLU(x_i) * ReLU(x_j) * (1 - clamp(x_k, 0, 1))
            ai = np.maximum(X[:, self.vars[0]], 0.0)
            aj = np.maximum(X[:, self.vars[1]], 0.0)
            ak = np.clip(X[:, self.vars[2]], 0.0, 1.0)
            return (ai * aj * (1.0 - ak)).astype(np.float64)
        raise ValueError(f"Unknown OperatorTerm kind={self.kind!r}")

    def n_nonlinear_params(self) -> int:
        if self.kind in ("linear", "square", "abs", "prod", "triple_prod", "and_not_triple"):
            return 0
        if self.kind in ("tanh", "repression"):
            return 2 if (self.kind == "tanh" and len(self.params) > 1 and abs(self.params[1]) > 1e-4) else 1
        if self.kind in ("sin", "cos", "sigmoid", "bump"):
            return 2
        if self.kind == "threshold_pair":
            return 3
        return len(self.params)

    def struct_nats(self) -> float:
        # Compact structural code (operator type + variable index); parameter precision is accounted in param_nats
        return float(1.5 + 0.5 * len(self.vars))

    def signature(self) -> str:
        """Coarse structural signature for deduplication (ignoring minor parameter drift)."""
        if self.kind in ("prod", "triple_prod"):
            v = ",".join(str(i) for i in sorted(self.vars))
        elif self.kind == "and_not_triple":
            v = f"{min(self.vars[0], self.vars[1])},{max(self.vars[0], self.vars[1])}|not:{self.vars[2]}"
        else:
            v = ",".join(str(i) for i in self.vars)
        if self.kind == "threshold_pair" and len(self.params) >= 5:
            sgn = f"{'+' if self.params[3] >= 0 else '-'}{'+' if self.params[4] >= 0 else '-'}"
            return f"{self.kind}({v}:{sgn})"
        return f"{self.kind}({v})"

    def format_expr(self, var_names: Optional[Sequence[str]] = None) -> str:
        def _vn(idx: int) -> str:
            return var_names[idx] if var_names is not None and idx < len(var_names) else f"x{idx}"

        if self.kind == "linear":
            return _vn(self.vars[0])
        if self.kind == "square":
            return f"{_vn(self.vars[0])}^2"
        if self.kind == "abs":
            return f"|{_vn(self.vars[0])}|"
        if self.kind == "tanh":
            s = self.params[0] if self.params else 1.0
            c = self.params[1] if len(self.params) > 1 else 0.0
            if abs(c) < 1e-3:
                return f"tanh({s:.2f}*{_vn(self.vars[0])})"
            return f"tanh({s:.2f}*({_vn(self.vars[0])}-{c:.2f}))"
        if self.kind in ("sin", "cos"):
            w = self.params[0] if self.params else 2.0
            p = self.params[1] if len(self.params) > 1 else 0.0
            return f"{self.kind}({w:.2f}*{_vn(self.vars[0])}{p:+.2f})"
        if self.kind == "sigmoid":
            s = self.params[0] if self.params else 3.0
            c = self.params[1] if len(self.params) > 1 else 0.0
            return f"sigmoid({s:.2f}*({_vn(self.vars[0])}-{c:.2f}))"
        if self.kind == "prod":
            return f"{_vn(self.vars[0])}*{_vn(self.vars[1])}"
        if self.kind == "threshold_pair":
            ci = self.params[0] if len(self.params) > 0 else 1.0
            cj = self.params[1] if len(self.params) > 1 else 1.0
            s = self.params[2] if len(self.params) > 2 else 6.0
            si = self.params[3] if len(self.params) > 3 else 1.0
            sj = self.params[4] if len(self.params) > 4 else 1.0
            op_i = ">" if si >= 0 else "<"
            op_j = ">" if sj >= 0 else "<"
            return f"gate({_vn(self.vars[0])}{op_i}{ci:.2f} & {_vn(self.vars[1])}{op_j}{cj:.2f}; s={s:.1f})"
        if self.kind == "bump":
            c = self.params[0] if len(self.params) > 0 else 0.0
            w = self.params[1] if len(self.params) > 1 else 1.0
            return f"exp(-0.5*(({_vn(self.vars[0])}-{c:.2f})/{w:.2f})^2)"
        if self.kind == "repression":
            k = self.params[0] if len(self.params) > 0 else 4.0
            return f"{_vn(self.vars[0])}/(1+{k:.1f}*relu({_vn(self.vars[1])}))"
        if self.kind == "triple_prod":
            return f"{_vn(self.vars[0])}*{_vn(self.vars[1])}*{_vn(self.vars[2])}"
        if self.kind == "and_not_triple":
            return f"relu({_vn(self.vars[0])})*relu({_vn(self.vars[1])})*(1-clip({_vn(self.vars[2])}))"
        return f"{self.kind}({self.vars})"


@dataclass(frozen=True)
class VarianceTerm:
    """Interpretable basis term for conditional log-variance log(sigma^2(x))."""

    kind: str
    var: int
    params: Tuple[float, ...] = ()
    provenance: str = "init"

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        x = X[:, self.var].astype(np.float64)
        if self.kind == "abs":
            return np.abs(x)
        if self.kind == "square":
            return x ** 2
        if self.kind == "hinge_abs":
            thr = self.params[0] if self.params else 0.8
            return _softplus(4.0 * (np.abs(x) - thr)) / 4.0
        if self.kind == "linear":
            return x
        raise ValueError(f"Unknown VarianceTerm kind={self.kind!r}")

    def signature(self) -> str:
        return f"var_{self.kind}({self.var})"

    def format_expr(self, var_names: Optional[Sequence[str]] = None) -> str:
        vn = var_names[self.var] if var_names is not None and self.var < len(var_names) else f"x{self.var}"
        if self.kind == "abs":
            return f"|{vn}|"
        if self.kind == "square":
            return f"{vn}^2"
        if self.kind == "hinge_abs":
            thr = self.params[0] if self.params else 0.8
            return f"softplus(|{vn}|-{thr:.2f})"
        return vn


@dataclass
class UncertaintyDecomposition:
    """4-way uncertainty decomposition per query point (Section 4)."""

    mean: np.ndarray
    aleatoric_var: np.ndarray
    param_var: np.ndarray
    structural_var: np.ndarray
    ood_score: np.ndarray
    total_var: np.ndarray
    measurement_noise_var: Optional[float] = None
    excess_unexplained_var: Optional[np.ndarray] = None

    def summary(self) -> Dict[str, float]:
        out = {
            "mean_aleatoric_var": float(np.mean(self.aleatoric_var)),
            "mean_param_var": float(np.mean(self.param_var)),
            "mean_structural_var": float(np.mean(self.structural_var)),
            "max_structural_var": float(np.max(self.structural_var)) if len(self.structural_var) else 0.0,
            "mean_ood_score": float(np.mean(self.ood_score)),
            "mean_total_var": float(np.mean(self.total_var)),
        }
        if self.measurement_noise_var is not None:
            out["measurement_noise_var"] = float(self.measurement_noise_var)
        if self.excess_unexplained_var is not None:
            out["mean_excess_unexplained_var"] = float(np.mean(self.excess_unexplained_var))
        return out


class InterpretableGenerativeModel:
    """Compact, interpretable generative model P_M(X, Y) = P_M(X) * P_M(Y | X).

    Supports:
      - Mean mechanism: mu(x) = beta_0 + sum_k beta_k * op_k(x)
      - Heteroscedastic conditional variance: log sigma^2_ale(x) = gamma_0 + sum_m gamma_m * v_m(x)
      - Laplace posterior covariance Sigma_beta for parameter uncertainty
      - Generative input density P_M(X) via compact Gaussian mixture + OOD Mahalanobis/kNN detector
      - Conditional sampling Y ~ P_M(Y | X) and joint sampling (X, Y) ~ P_M(X, Y)
    """

    def __init__(
        self,
        terms: Optional[Sequence[OperatorTerm]] = None,
        variance_terms: Optional[Sequence[VarianceTerm]] = None,
        ridge_lambda: float = 1e-2,
        var_ridge: float = 1e-2,
        var_names: Optional[Sequence[str]] = None,
        name: str = "M0",
    ):
        self.terms: List[OperatorTerm] = list(terms) if terms is not None else []
        self.variance_terms: List[VarianceTerm] = list(variance_terms) if variance_terms is not None else []
        self.ridge_lambda = float(ridge_lambda)
        self.var_ridge = float(var_ridge)
        self.var_names = list(var_names) if var_names is not None else None
        self.name = name

        # Fitted parameters
        self.beta_: Optional[np.ndarray] = None
        self.beta_cov_: Optional[np.ndarray] = None
        self.gamma_: Optional[np.ndarray] = None
        self.n_train_: int = 0
        self.n_features_: int = 0

        # Input generative model P_M(X) + OOD calibration
        self._gmm_x: Optional[GaussianMixture] = None
        self._x_mean: Optional[np.ndarray] = None
        self._x_cov_inv: Optional[np.ndarray] = None
        self._x_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._x_train_ref: Optional[np.ndarray] = None
        self._mahal_scale: float = 1.0
        self._knn_scale: float = 1.0

    def clone(self, new_name: Optional[str] = None) -> "InterpretableGenerativeModel":
        c = copy.deepcopy(self)
        if new_name is not None:
            c.name = new_name
        return c

    def design_matrix(self, X: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        cols = [np.ones(N, dtype=np.float64)]
        for t in self.terms:
            cols.append(t.evaluate(X))
        return np.column_stack(cols)

    def variance_design_matrix(self, X: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        cols = [np.ones(N, dtype=np.float64)]
        for vt in self.variance_terms:
            cols.append(vt.evaluate(X))
        return np.column_stack(cols)

    def _fit_input_model(self, X: np.ndarray, seed: int = 0) -> None:
        N, D = X.shape
        self.n_features_ = D
        self._x_mean = np.mean(X, axis=0)
        cov = np.cov(X.T) + 1e-4 * np.eye(D)
        self._x_cov_inv = np.linalg.inv(cov)
        self._x_bounds = (np.min(X, axis=0), np.max(X, axis=0))
        # Keep bounded subsample strictly for OOD density distance (not used for sampling!)
        rng = np.random.default_rng(seed)
        ref_n = min(N, 500)
        ref_idx = rng.choice(N, size=ref_n, replace=False) if N > ref_n else np.arange(N)
        self._x_train_ref = X[ref_idx].copy()

        # Select compact GMM (1..2 components) by BIC for P_M(X)
        best_gmm = None
        best_bic = float("inf")
        for k in (1, 2):
            if N < 20 * k:
                continue
            gmm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=1e-4, random_state=seed)
            gmm.fit(X)
            bic = float(gmm.bic(X))
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
        self._gmm_x = best_gmm

        # Calibrate OOD scales on training distribution
        diff = X - self._x_mean[None, :]
        md = np.sqrt(np.maximum(np.sum((diff @ self._x_cov_inv) * diff, axis=1), 0.0))
        self._mahal_scale = max(float(np.percentile(md, 90)), 1e-3)
        dists = cdist(self._x_train_ref, self._x_train_ref)
        np.fill_diagonal(dists, np.inf)
        k_nn = min(5, max(1, len(self._x_train_ref) - 1))
        knn_d = np.mean(np.partition(dists, k_nn - 1, axis=1)[:, :k_nn], axis=1)
        self._knn_scale = max(float(np.percentile(knn_d, 90)), 1e-3)

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0, n_irls: int = 3) -> "InterpretableGenerativeModel":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        N = len(y)
        self.n_train_ = N
        self._fit_input_model(X, seed=seed)

        Phi = self.design_matrix(X)
        P = Phi.shape[1]
        reg_mat = self.ridge_lambda * np.eye(P)
        reg_mat[0, 0] = 1e-6  # do not heavily shrink intercept

        # Initial OLS / ridge fit
        w_obs = np.ones(N, dtype=np.float64)
        beta = np.linalg.solve(Phi.T @ Phi + reg_mat, Phi.T @ y)
        Vmat = self.variance_design_matrix(X)
        M_v = Vmat.shape[1]
        gamma = np.zeros(M_v, dtype=np.float64)
        gamma[0] = math.log(max(float(np.mean((y - Phi @ beta) ** 2)), 1e-5))

        for _ in range(max(1, n_irls)):
            resid = y - Phi @ beta
            r2 = resid ** 2
            if M_v == 1:
                dof = max(N - P, 1)
                var_est = max(float(np.sum(r2) / dof), 1e-5)
                gamma = np.array([math.log(var_est)], dtype=np.float64)
            else:
                def _var_nll(g: np.ndarray) -> Tuple[float, np.ndarray]:
                    lv = np.clip(Vmat @ g, -8.0, 5.0)
                    inv_v = np.exp(-lv)
                    nll = 0.5 * float(np.mean(lv + r2 * inv_v))
                    pen = 0.5 * self.var_ridge * float(np.sum(g[1:] ** 2))
                    grad = 0.5 * (Vmat.T @ (1.0 - r2 * inv_v)) / N
                    grad[1:] += self.var_ridge * g[1:]
                    return nll + pen, grad

                res_opt = minimize(_var_nll, gamma, jac=True, method="BFGS", options={"maxiter": 80})
                gamma = res_opt.x.astype(np.float64)

            var_hat = np.exp(np.clip(Vmat @ gamma, -8.0, 5.0))
            w_obs = 1.0 / np.maximum(var_hat, 1e-5)
            # Weighted ridge least squares
            Phi_w = Phi * w_obs[:, None]
            prec = Phi.T @ Phi_w + reg_mat
            beta = np.linalg.solve(prec, Phi_w.T @ y)

        # Final Laplace posterior covariance Sigma_beta = (Phi^T W Phi + lambda I)^-1
        var_hat = np.exp(np.clip(Vmat @ gamma, -8.0, 5.0))
        w_obs = 1.0 / np.maximum(var_hat, 1e-5)
        prec = Phi.T @ (Phi * w_obs[:, None]) + reg_mat
        self.beta_ = beta.astype(np.float64)
        self.beta_cov_ = np.linalg.inv(prec).astype(np.float64)
        self.gamma_ = gamma.astype(np.float64)
        return self

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        assert self.beta_ is not None, "Model must be fitted first."
        X = np.asarray(X, dtype=np.float64)
        return (self.design_matrix(X) @ self.beta_).astype(np.float64)

    def predict_aleatoric_var(self, X: np.ndarray) -> np.ndarray:
        assert self.gamma_ is not None, "Model must be fitted first."
        X = np.asarray(X, dtype=np.float64)
        lv = np.clip(self.variance_design_matrix(X) @ self.gamma_, -8.0, 5.0)
        return np.exp(lv).astype(np.float64)

    def predict_param_var(self, X: np.ndarray) -> np.ndarray:
        assert self.beta_cov_ is not None, "Model must be fitted first."
        X = np.asarray(X, dtype=np.float64)
        Phi = self.design_matrix(X)
        return np.maximum(np.sum((Phi @ self.beta_cov_) * Phi, axis=1), 0.0).astype(np.float64)

    def compute_ood_score(self, X: np.ndarray) -> np.ndarray:
        """Extrapolation / OOD score combining Mahalanobis distance and k-NN distance (0 ~ in-dist, >1 ~ OOD)."""
        assert self._x_mean is not None and self._x_cov_inv is not None and self._x_train_ref is not None
        X = np.asarray(X, dtype=np.float64)
        diff = X - self._x_mean[None, :]
        md = np.sqrt(np.maximum(np.sum((diff @ self._x_cov_inv) * diff, axis=1), 0.0))
        md_norm = np.maximum(0.0, md / self._mahal_scale - 0.8)

        dists = cdist(X, self._x_train_ref)
        k_nn = min(5, len(self._x_train_ref))
        knn_d = np.mean(np.partition(dists, k_nn - 1, axis=1)[:, :k_nn], axis=1)
        knn_norm = np.maximum(0.0, knn_d / self._knn_scale - 0.8)
        return (0.5 * md_norm + 0.5 * knn_norm).astype(np.float64)

    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mu = self.predict_mean(X)
        v_ale = self.predict_aleatoric_var(X)
        v_par = self.predict_param_var(X)
        ood = self.compute_ood_score(X)
        return mu, v_ale, v_par, ood

    def sample_conditional(self, X: np.ndarray, seed: int = 0, include_param_uncertainty: bool = False) -> np.ndarray:
        """Generate synthetic output Y ~ P_M(Y | X) given experimental or candidate inputs X."""
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float64)
        v_ale = self.predict_aleatoric_var(X)
        if include_param_uncertainty and self.beta_cov_ is not None:
            beta_draw = rng.multivariate_normal(self.beta_, self.beta_cov_)
            mu = self.design_matrix(X) @ beta_draw
        else:
            mu = self.predict_mean(X)
        return (mu + rng.normal(0.0, np.sqrt(np.maximum(v_ale, 1e-8)))).astype(np.float64)

    def sample_inputs(self, n: int, seed: int = 0, decorrelate_strength: float = 0.0, bounds_pad: float = 0.0) -> np.ndarray:
        """Sample synthetic inputs X ~ P_M(X), optionally decorrelating or expanding support for interventions."""
        rng = np.random.default_rng(seed)
        assert self._gmm_x is not None and self._x_bounds is not None
        lo, hi = self._x_bounds
        if decorrelate_strength <= 0.0 and bounds_pad <= 0.0:
            X_s, _ = self._gmm_x.sample(n)
            # Re-seed deterministically via numpy sampling from GMM parameters
            comp = rng.choice(len(self._gmm_x.weights_), size=n, p=self._gmm_x.weights_)
            X_out = np.zeros((n, self.n_features_), dtype=np.float64)
            for k in range(len(self._gmm_x.weights_)):
                mask = comp == k
                if np.any(mask):
                    X_out[mask] = rng.multivariate_normal(self._gmm_x.means_[k], self._gmm_x.covariances_[k], size=int(np.sum(mask)))
            return np.clip(X_out, lo - 0.15, hi + 0.15)

        # Counterfactual / interventional sampling: interpolate covariance toward diagonal
        comp = rng.choice(len(self._gmm_x.weights_), size=n, p=self._gmm_x.weights_)
        X_out = np.zeros((n, self.n_features_), dtype=np.float64)
        for k in range(len(self._gmm_x.weights_)):
            mask = comp == k
            if np.any(mask):
                cov_k = self._gmm_x.covariances_[k]
                diag_k = np.diag(np.diag(cov_k))
                cov_mix = (1.0 - decorrelate_strength) * cov_k + decorrelate_strength * diag_k
                X_out[mask] = rng.multivariate_normal(self._gmm_x.means_[k], cov_mix, size=int(np.sum(mask)))
        return np.clip(X_out, lo - bounds_pad, hi + bounds_pad)

    def sample_joint(self, n: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        X_s = self.sample_inputs(n, seed=seed)
        Y_s = self.sample_conditional(X_s, seed=seed + 1009)
        return X_s, Y_s

    def nll_nats(self, X: np.ndarray, y: np.ndarray, include_param_var: bool = True) -> float:
        """Mean strictly proper Gaussian negative log-likelihood (nats/sample)."""
        mu = self.predict_mean(X)
        v = self.predict_aleatoric_var(X)
        if include_param_var:
            v = v + self.predict_param_var(X)
        v = np.maximum(v, 1e-6)
        err2 = (np.asarray(y, dtype=np.float64).ravel() - mu) ** 2
        return float(np.mean(0.5 * (np.log(2.0 * np.pi * v) + err2 / v)))

    def complexity_nats(self, n_ref: Optional[int] = None) -> Dict[str, float]:
        n = max(int(n_ref or self.n_train_ or 2), 2)
        k_lin = 1 + len(self.terms)
        k_nl = sum(t.n_nonlinear_params() for t in self.terms)
        k_var = 1 + len(self.variance_terms)
        k_eff = k_lin + k_nl + k_var
        param_nats = 0.5 * k_eff * math.log(n)
        struct_nats = sum(t.struct_nats() for t in self.terms) + 2.0 * len(self.variance_terms)
        return {
            "k_eff": float(k_eff),
            "n_terms": float(len(self.terms)),
            "n_variance_terms": float(len(self.variance_terms)),
            "param_nats": float(param_nats),
            "struct_nats": float(struct_nats),
            "total_model_nats": float(param_nats + struct_nats),
        }

    def mdl_score(self, X: np.ndarray, y: np.ndarray, n_train_ref: Optional[int] = None) -> Dict[str, float]:
        N = len(y)
        nll = self.nll_nats(X, y, include_param_var=True)
        comp = self.complexity_nats(n_ref=n_train_ref or self.n_train_ or N)
        # Scale model penalty cleanly to evaluation set size when evaluating on dev
        scale = float(N) / max(float(n_train_ref or self.n_train_ or N), 1.0)
        mdl_nats = N * nll + comp["total_model_nats"] * scale
        mu = self.predict_mean(X)
        mse = float(np.mean((y - mu) ** 2))
        r2 = 1.0 - mse / max(float(np.var(y)), 1e-12)
        return {
            "nll_nats": round(nll, 5),
            "nll_bits": round(nll / math.log(2.0), 5),
            "mdl_nats": round(mdl_nats, 3),
            "mdl_per_sample": round(mdl_nats / max(N, 1), 5),
            "mse": round(mse, 5),
            "r2": round(r2, 5),
            **{k: round(v, 3) for k, v in comp.items()},
        }

    def anti_copying_audit(self, X_train: np.ndarray, y_train: np.ndarray, X_dev: np.ndarray, y_dev: np.ndarray, seed: int = 0) -> Dict[str, Any]:
        """Verify generated outputs do not trivially copy/memorize training observations.

        Uses matched reference sample sizes min(|train|, |dev|) so expected NN ratio is 1.0 under zero copying.
        """
        rng = np.random.default_rng(seed + 17)
        m_ref = min(len(X_train), len(X_dev), 300)
        tr_idx = rng.choice(len(X_train), size=m_ref, replace=False) if len(X_train) > m_ref else np.arange(len(X_train))
        dv_idx = rng.choice(len(X_dev), size=m_ref, replace=False) if len(X_dev) > m_ref else np.arange(len(X_dev))

        X_gen, y_gen = self.sample_joint(m_ref, seed=seed)
        Z_tr = np.column_stack([X_train[tr_idx], y_train[tr_idx]])
        Z_dv = np.column_stack([X_dev[dv_idx], y_dev[dv_idx]])
        Z_gn = np.column_stack([X_gen, y_gen])
        mu = np.mean(Z_tr, axis=0, keepdims=True)
        sd = np.maximum(np.std(Z_tr, axis=0, keepdims=True), 1e-6)
        Z_tr_s = (Z_tr - mu) / sd
        Z_dv_s = (Z_dv - mu) / sd
        Z_gn_s = (Z_gn - mu) / sd

        d_gn_tr = np.min(cdist(Z_gn_s, Z_tr_s), axis=1)
        d_gn_dv = np.min(cdist(Z_gn_s, Z_dv_s), axis=1)
        # Memorization would make generated points systematically closer to train than dev at matched N
        ratio = float(np.median(d_gn_tr) / max(np.median(d_gn_dv), 1e-6))
        exact_copy_frac = float(np.mean(d_gn_tr < 0.05))
        return {
            "median_nn_dist_train": round(float(np.median(d_gn_tr)), 4),
            "median_nn_dist_dev": round(float(np.median(d_gn_dv)), 4),
            "train_to_dev_nn_ratio": round(ratio, 4),
            "near_exact_copy_frac": round(exact_copy_frac, 4),
            "passed_anti_copying": bool(ratio >= 0.78 and exact_copy_frac < 0.02),
        }

    def describe_equation(self) -> str:
        assert self.beta_ is not None and self.gamma_ is not None
        se = np.sqrt(np.maximum(np.diag(self.beta_cov_), 0.0)) if self.beta_cov_ is not None else np.zeros_like(self.beta_)
        parts = [f"{self.beta_[0]:+.3f}"]
        for idx, t in enumerate(self.terms, start=1):
            parts.append(f"{self.beta_[idx]:+.3f}(±{se[idx]:.2f})*{t.format_expr(self.var_names)}")
        mean_eq = "Y = " + " ".join(parts)
        v_parts = [f"{self.gamma_[0]:+.3f}"]
        for idx, vt in enumerate(self.variance_terms, start=1):
            v_parts.append(f"{self.gamma_[idx]:+.3f}*{vt.format_expr(self.var_names)}")
        var_eq = "log(sigma^2) = " + " ".join(v_parts)
        return f"{mean_eq}  |  {var_eq}"

    def active_variables(self) -> List[int]:
        s = set()
        for t in self.terms:
            s.update(t.vars)
        return sorted(s)

    def parameter_summary(self) -> List[Dict[str, Any]]:
        assert self.beta_ is not None and self.beta_cov_ is not None
        se = np.sqrt(np.maximum(np.diag(self.beta_cov_), 1e-12))
        rows = [{"term": "intercept", "coef": round(float(self.beta_[0]), 4), "se": round(float(se[0]), 4), "z": round(float(self.beta_[0] / se[0]), 2)}]
        for i, t in enumerate(self.terms, start=1):
            rows.append({
                "term": t.format_expr(self.var_names),
                "kind": t.kind,
                "vars": list(t.vars),
                "provenance": t.provenance,
                "coef": round(float(self.beta_[i]), 4),
                "se": round(float(se[i]), 4),
                "z": round(float(self.beta_[i] / se[i]), 2),
            })
        return rows


class HypothesisPool:
    """Maintains competing plausible interpretable generative hypotheses & computes 4-way uncertainty."""

    def __init__(self, max_hypotheses: int = 8, plausibility_delta_nats_per_sample: float = 0.04):
        self.max_hypotheses = int(max_hypotheses)
        self.plausibility_delta_nats_per_sample = float(plausibility_delta_nats_per_sample)
        self.hypotheses: List[InterpretableGenerativeModel] = []
        self.dev_scores: List[Dict[str, float]] = []
        self.weights: np.ndarray = np.array([], dtype=np.float64)
        self.measurement_noise_var: Optional[float] = None

    @property
    def preferred(self) -> InterpretableGenerativeModel:
        assert self.hypotheses, "HypothesisPool is empty."
        return self.hypotheses[int(np.argmax(self.weights))]

    def update(
        self,
        candidates: Sequence[InterpretableGenerativeModel],
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        n_train: int,
    ) -> Dict[str, Any]:
        """Score, deduplicate, prune implausible hypotheses, and compute Bayesian/MDL weights."""
        # Deduplicate by structural signature AND functional equivalence (e.g. tanh(ax) == 2*sigmoid(2ax)-1)
        by_sig: Dict[str, Tuple[InterpretableGenerativeModel, Dict[str, float]]] = {}
        for m in candidates:
            sig = "|".join(sorted(t.signature() for t in m.terms)) + "||" + "|".join(sorted(v.signature() for v in m.variance_terms))
            sc = m.mdl_score(X_dev, y_dev, n_train_ref=n_train)
            if sig not in by_sig or sc["mdl_nats"] < by_sig[sig][1]["mdl_nats"]:
                by_sig[sig] = (m, sc)

        ranked_raw = sorted(by_sig.values(), key=lambda pair: pair[1]["mdl_nats"])
        # Functional equivalence quotienting on decorrelated probe points (keeps lower-MDL parameterization)
        probe_X = ranked_raw[0][0].sample_inputs(min(80, max(20, len(X_dev))), seed=12345, decorrelate_strength=0.95)
        ranked: List[Tuple[InterpretableGenerativeModel, Dict[str, float]]] = []
        kept_preds: List[np.ndarray] = []
        for m, sc in ranked_raw:
            pm = m.predict_mean(probe_X)
            if any(float(np.max(np.abs(pm - prev_p))) < 1e-2 for prev_p in kept_preds):
                continue
            ranked.append((m, sc))
            kept_preds.append(pm)
        best_mdl_ps = ranked[0][1]["mdl_per_sample"]

        # Keep competing hypotheses within plausibility window
        kept = []
        for m, sc in ranked:
            if (sc["mdl_per_sample"] - best_mdl_ps) <= self.plausibility_delta_nats_per_sample:
                kept.append((m, sc))
            if len(kept) >= self.max_hypotheses:
                break

        self.hypotheses = [m for m, _ in kept]
        self.dev_scores = [sc for _, sc in kept]

        # Posterior model weights w_k proportional to exp(-delta_mdl_nats)
        # Temper gently by 1/sqrt(N_dev) if needed only for numerical stability; use true BIC/MDL delta
        mdls = np.array([sc["mdl_nats"] for sc in self.dev_scores], dtype=np.float64)
        rel = mdls - np.min(mdls)
        # Clamp extreme exponent differences while keeping genuine near-ties close in weight
        log_w = -0.5 * np.minimum(rel, 50.0)
        w = np.exp(log_w - np.max(log_w))
        self.weights = w / np.sum(w)

        return self.summary()

    def discover_collinear_rivals(
        self,
        base_model: InterpretableGenerativeModel,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        corr_threshold: float = 0.85,
        seed: int = 0,
    ) -> List[InterpretableGenerativeModel]:
        """Automatically generate rival explanations by swapping strongly collinear variables
        or testing alternative functional forms for active nonlinear terms.

        This operationalizes Section 4 ('Maintain competing plausible hypotheses') without
        requiring ground-truth knowledge: whenever x_i and x_j are highly correlated in D_train,
        a model using x_i vs x_j is genuinely underdetermined on existing data!
        """
        rivals: List[InterpretableGenerativeModel] = [base_model]
        corr = np.corrcoef(X_train.T)
        D = X_train.shape[1]
        active = base_model.active_variables()

        for v_i in active:
            for v_j in range(D):
                if v_j == v_i or abs(float(corr[v_i, v_j])) < corr_threshold:
                    continue
                # Create rival swapping v_i -> v_j across all terms referencing v_i
                new_terms = []
                for t in base_model.terms:
                    if v_i in t.vars:
                        swapped_vars = tuple(v_j if vv == v_i else vv for vv in t.vars)
                        if len(set(swapped_vars)) == len(swapped_vars):
                            new_terms.append(OperatorTerm(t.kind, swapped_vars, t.params, provenance=f"collinear_rival:{v_i}->{v_j}"))
                        else:
                            new_terms.append(t)
                    else:
                        new_terms.append(t)
                rival = InterpretableGenerativeModel(
                    terms=new_terms,
                    variance_terms=list(base_model.variance_terms),
                    ridge_lambda=base_model.ridge_lambda,
                    var_ridge=base_model.var_ridge,
                    var_names=base_model.var_names,
                    name=f"{base_model.name}_swap_x{v_i}_to_x{v_j}",
                ).fit(X_train, y_train, seed=seed)
                rivals.append(rival)

                # Also create a shared/symmetric rival (both x_i and x_j active)
                both_terms = list(base_model.terms)
                existing_sigs = {t.signature() for t in both_terms}
                for t in base_model.terms:
                    if t.vars == (v_i,):
                        t_alt = OperatorTerm(t.kind, (v_j,), t.params, provenance=f"collinear_both:{v_i}+{v_j}")
                        if t_alt.signature() not in existing_sigs:
                            both_terms.append(t_alt)
                            existing_sigs.add(t_alt.signature())
                if len(both_terms) > len(base_model.terms):
                    rival_both = InterpretableGenerativeModel(
                        terms=both_terms,
                        variance_terms=list(base_model.variance_terms),
                        ridge_lambda=base_model.ridge_lambda,
                        var_ridge=base_model.var_ridge,
                        var_names=base_model.var_names,
                        name=f"{base_model.name}_both_x{v_i}_x{v_j}",
                    ).fit(X_train, y_train, seed=seed + 1)
                    rivals.append(rival_both)

        # Also test genuinely distinct functional-form rival (e.g. linear vs saturating tanh)
        for idx, t in enumerate(base_model.terms):
            if t.kind == "tanh":
                alt_terms = list(base_model.terms)
                alt_terms[idx] = OperatorTerm("linear", t.vars, (), provenance="form_rival:linear")
                rival_f = InterpretableGenerativeModel(
                    terms=alt_terms,
                    variance_terms=list(base_model.variance_terms),
                    ridge_lambda=base_model.ridge_lambda,
                    var_ridge=base_model.var_ridge,
                    var_names=base_model.var_names,
                    name=f"{base_model.name}_linear_x{t.vars[0]}",
                ).fit(X_train, y_train, seed=seed + 2)
                rivals.append(rival_f)

        self.update(rivals, X_dev, y_dev, n_train=len(X_train))
        return self.hypotheses

    def decompose_uncertainty(self, X: np.ndarray) -> UncertaintyDecomposition:
        """Exact 4-way uncertainty decomposition via law of total variance across HypothesisPool."""
        assert self.hypotheses, "HypothesisPool is empty."
        X = np.asarray(X, dtype=np.float64)
        mus, v_ales, v_pars, oods = [], [], [], []
        for m in self.hypotheses:
            mu_k, va_k, vp_k, od_k = m.predict_with_uncertainty(X)
            mus.append(mu_k)
            v_ales.append(va_k)
            v_pars.append(vp_k)
            oods.append(od_k)

        M_mu = np.stack(mus, axis=0)      # [K, N]
        M_va = np.stack(v_ales, axis=0)   # [K, N]
        M_vp = np.stack(v_pars, axis=0)   # [K, N]
        M_od = np.stack(oods, axis=0)     # [K, N]
        w = self.weights[:, None]         # [K, 1]

        mean_pred = np.sum(w * M_mu, axis=0)
        ale_var = np.sum(w * M_va, axis=0)
        par_var = np.sum(w * M_vp, axis=0)
        str_var = np.sum(w * (M_mu - mean_pred[None, :]) ** 2, axis=0)
        ood_sc = np.sum(w * M_od, axis=0)
        tot_var = ale_var + par_var + str_var

        excess = None
        if self.measurement_noise_var is not None:
            excess = np.maximum(0.0, ale_var - self.measurement_noise_var)

        return UncertaintyDecomposition(
            mean=mean_pred,
            aleatoric_var=ale_var,
            param_var=par_var,
            structural_var=str_var,
            ood_score=ood_sc,
            total_var=tot_var,
            measurement_noise_var=self.measurement_noise_var,
            excess_unexplained_var=excess,
        )

    def hypothesis_entropy_bits(self) -> float:
        w = np.clip(self.weights, 1e-12, 1.0)
        return float(-np.sum(w * np.log2(w)))

    def summary(self) -> Dict[str, Any]:
        return {
            "n_competing_hypotheses": len(self.hypotheses),
            "hypothesis_entropy_bits": round(self.hypothesis_entropy_bits(), 4),
            "hypotheses": [
                {
                    "name": m.name,
                    "posterior_weight": round(float(w), 4),
                    "equation": m.describe_equation(),
                    **sc,
                }
                for m, sc, w in zip(self.hypotheses, self.dev_scores, self.weights)
            ],
        }


# ---------------------------------------------------------------------------
# Continuous Operator Fitting Helpers (for Invention, Revision & Specialization)
# ---------------------------------------------------------------------------

def fit_sin_operator(x_col: np.ndarray, target: np.ndarray, var_idx: int, provenance: str = "invented_sin") -> Tuple[OperatorTerm, float]:
    """Discover dominant oscillatory frequency & phase via grid search + continuous polish."""
    freqs = np.linspace(0.7, 5.0, 44)
    best_r2 = -1.0
    best_params = (2.0, 0.0)
    t_var = max(float(np.var(target)), 1e-12)
    for w in freqs:
        A = np.column_stack([np.sin(w * x_col), np.cos(w * x_col), np.ones_like(x_col)])
        coef, *_ = np.linalg.lstsq(A, target, rcond=None)
        pred = A @ coef
        r2 = 1.0 - float(np.mean((target - pred) ** 2)) / t_var
        if r2 > best_r2:
            best_r2 = r2
            amp_s, amp_c = float(coef[0]), float(coef[1])
            phase = math.atan2(amp_c, amp_s)
            best_params = (float(w), float(phase))

    def _obj(p: np.ndarray) -> float:
        f = np.sin(p[0] * x_col + p[1])
        A = np.column_stack([f, np.ones_like(x_col)])
        c, *_ = np.linalg.lstsq(A, target, rcond=None)
        return float(np.mean((target - A @ c) ** 2))

    res = minimize(_obj, np.array(best_params), method="Nelder-Mead", options={"maxiter": 120})
    w_opt, ph_opt = float(np.clip(res.x[0], 0.3, 8.0)), float(((res.x[1] + math.pi) % (2 * math.pi)) - math.pi)
    f_opt = np.sin(w_opt * x_col + ph_opt)
    A = np.column_stack([f_opt, np.ones_like(x_col)])
    c, *_ = np.linalg.lstsq(A, target, rcond=None)
    r2_opt = 1.0 - float(np.mean((target - A @ c) ** 2)) / t_var
    return OperatorTerm("sin", (var_idx,), (round(w_opt, 4), round(ph_opt, 4)), provenance=provenance), float(r2_opt)


def fit_tanh_operator(x_col: np.ndarray, target: np.ndarray, var_idx: int, provenance: str = "specialized_tanh") -> Tuple[OperatorTerm, float]:
    """Fit saturating tanh(scale * (x - shift)) to 1D target."""
    t_var = max(float(np.var(target)), 1e-12)

    def _obj(p: np.ndarray) -> float:
        s = float(np.clip(p[0], 0.2, 6.0))
        c = float(np.clip(p[1], -1.5, 1.5))
        f = np.tanh(s * (x_col - c))
        A = np.column_stack([f, np.ones_like(x_col)])
        coef, *_ = np.linalg.lstsq(A, target, rcond=None)
        return float(np.mean((target - A @ coef) ** 2))

    best_res = None
    for s0 in (0.8, 1.5, 2.5):
        r = minimize(_obj, np.array([s0, 0.0]), method="Nelder-Mead", options={"maxiter": 100})
        if best_res is None or r.fun < best_res.fun:
            best_res = r
    s_opt = float(np.clip(best_res.x[0], 0.2, 6.0))
    c_opt = float(np.clip(best_res.x[1], -1.5, 1.5))
    if abs(c_opt) < 0.08:
        c_opt = 0.0
    f_opt = np.tanh(s_opt * (x_col - c_opt))
    A = np.column_stack([f_opt, np.ones_like(x_col)])
    coef, *_ = np.linalg.lstsq(A, target, rcond=None)
    r2_opt = 1.0 - float(np.mean((target - A @ coef) ** 2)) / t_var
    return OperatorTerm("tanh", (var_idx,), (round(s_opt, 4), round(c_opt, 4)), provenance=provenance), float(r2_opt)


def fit_rare_threshold_pair_operator(
    X: np.ndarray,
    target: np.ndarray,
    i: int,
    j: int,
    provenance: str = "invented_rare_corner",
) -> Tuple[Optional[OperatorTerm], float]:
    """Detect and fit a localized rare corner interaction sigma(s*si*(x_i-ci))*sigma(s*sj*(x_j-cj))."""
    xi, xj = X[:, i], X[:, j]
    t_var = max(float(np.var(target)), 1e-12)
    best_r2 = 0.0
    best_cfg = None

    # Scan 4 quadrants at upper/lower quantiles (captures 2%..15% rare corners)
    for si in (1.0, -1.0):
        for sj in (1.0, -1.0):
            qi_vals = np.quantile(xi, [0.75, 0.85, 0.90] if si > 0 else [0.25, 0.15, 0.10])
            qj_vals = np.quantile(xj, [0.75, 0.85, 0.90] if sj > 0 else [0.25, 0.15, 0.10])
            for ci in qi_vals:
                mi = (xi >= ci) if si > 0 else (xi <= ci)
                for cj in qj_vals:
                    mj = (xj >= cj) if sj > 0 else (xj <= cj)
                    m = mi & mj
                    cnt = int(np.sum(m))
                    if cnt < 5 or cnt > int(0.30 * len(target)):
                        continue
                    g = _sigmoid(6.0 * si * (xi - ci)) * _sigmoid(6.0 * sj * (xj - cj))
                    A = np.column_stack([g, np.ones_like(g)])
                    c, *_ = np.linalg.lstsq(A, target, rcond=None)
                    r2 = 1.0 - float(np.mean((target - A @ c) ** 2)) / t_var
                    if r2 > best_r2:
                        best_r2 = r2
                        best_cfg = (float(ci), float(cj), 6.0, si, sj)

    if best_cfg is None or best_r2 < 0.015:
        return None, 0.0

    ci0, cj0, s0, si, sj = best_cfg

    def _obj(p: np.ndarray) -> float:
        ci_v, cj_v = float(p[0]), float(p[1])
        sl_v = float(np.clip(p[2], 2.0, 14.0))
        g = _sigmoid(sl_v * si * (xi - ci_v)) * _sigmoid(sl_v * sj * (xj - cj_v))
        if float(np.std(g)) < 1e-5:
            return float(np.var(target))
        A = np.column_stack([g, np.ones_like(g)])
        c, *_ = np.linalg.lstsq(A, target, rcond=None)
        return float(np.mean((target - A @ c) ** 2))

    res = minimize(_obj, np.array([ci0, cj0, s0]), method="Nelder-Mead", options={"maxiter": 140})
    ci_f, cj_f, sl_f = float(res.x[0]), float(res.x[1]), float(np.clip(res.x[2], 2.0, 14.0))
    g_f = _sigmoid(sl_f * si * (xi - ci_f)) * _sigmoid(sl_f * sj * (xj - cj_f))
    A = np.column_stack([g_f, np.ones_like(g_f)])
    c, *_ = np.linalg.lstsq(A, target, rcond=None)
    r2_f = 1.0 - float(np.mean((target - A @ c) ** 2)) / t_var
    term = OperatorTerm(
        "threshold_pair",
        (i, j),
        (round(ci_f, 4), round(cj_f, 4), round(sl_f, 3), si, sj),
        provenance=provenance,
    )
    return term, float(r2_f)
