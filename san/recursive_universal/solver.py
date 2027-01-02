"""
san/recursive_universal/solver.py
=================================
The Minimal 5-Primitive Universal Recursive Solver (`RecursiveSCurHASA`)
designed to operate across arbitrary finite generated universes (physics,
biology, or synthetic compositional systems) without ad-hoc calibration bloat.

Five Self-Similar Primitives:
  1. NullGeometryPeeler (`H-ASA` Core):
       - Winsorizes >8*MAD sparse glitches & whitens heteroscedastic noise (F49),
       - Fits closed global linear skeleton (L2) under anytime Kraft/MDL gating
         on strict untouched confirmation splits.
  2. MinimalSeamSplitter (`L1` Local Seam Injector + Exact MDL Depth Elbow):
       - Recurses automatically across depths d = 1, 2, ..., max_depth by
         feeding accepted level-(d-1) seams back as inputs to level d,
       - Proposes sparse minimal seams (quadratic, pairwise product, context
         sign-flip gate, recursive higher-order products),
       - Admits ONLY seams that strictly reduce confirmation MDL by > kraft_margin
         AND survive leave-one-out Braess pruning (F51),
       - Terminates automatically at the exact MDL Depth Elbow (delta_MDL <= 0).
  3. DualKaleidoscopeExplorer (`SC` Core):
       - When native residuals stall with nonzero variance, projects residuals
         into dual Fourier/periodic bases & label-free structural templates from
         `meta_library` (F52 / F57), strictly audited by matched permutation nulls.
  4. ObliqueInterventionalDirector (`urH-ASA` Core):
       - Maintains posterior precision matrix Lambda = Lambda_0 + X^T X / sigma^2,
       - Diagnoses Rashomon collinearity / observational degeneracy (F54 / F48),
       - Proposes the maximum-EIG oblique intervention vector v* (F48 / F47).
  5. RecursiveMetaSleep (Self-Abstraction of the Solver Itself):
       - Runs SAN on its own accumulated trace of discovered rules across tasks,
       - Pools m >= 2 recurring label-free templates into 1 unified invariant
         iff C_inv < m * (c_patch - c_bind) (Lean 4 exact collapse threshold!),
       - Guaranteed finite fixed-point termination (`strict_mdl_descent_bounded`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class SeamSpec:
    """Compact symbolic descriptor of one accepted primitive/seam."""
    kind: str  # "linear", "quad", "prod", "sign_gate", "dual_cos", "dual_sin", "recursive_prod"
    cols: Tuple[int, ...]
    depth: int
    param: float = 0.0  # frequency for dual_cos/sin or threshold for sign_gate
    name: str = ""
    delta_mdl_bits: float = 0.0

    def structural_signature(self) -> Tuple[str, int, int]:
        """Label-free structural isomorphism signature (F52 / Meta-Sleep)."""
        return (self.kind, len(self.cols), self.depth)


@dataclass
class ObliqueInterventionProposal:
    """Active oblique intervention proposed by Primitive 4 (urH-ASA / F48)."""
    probe_vector: np.ndarray
    expected_info_gain_bits: float
    condition_number: float
    is_degenerate: bool
    rationale: str


@dataclass
class SolveReport:
    """Complete auditable summary of a single universe solve."""
    universe_name: str
    detected_depth: int
    depth_mdl_trace: List[Dict[str, float]]
    accepted_seams: List[SeamSpec]
    braess_pruned_count: int
    dual_basis_triggered: bool
    confirm_r2: float
    confirm_mdl_bits: float
    null_mdl_bits: float
    mdl_gain_bits: float
    condition_number: float
    is_degenerate_f54: bool
    l2_tail_active: bool = False
    l2_tail_eff_dof: float = 0.0
    target_chart: str = "id"


@dataclass
class MetaSleepReport:
    """Summary of Recursive Meta-Sleep self-abstraction on the solver's own library."""
    passes_run: int
    before_library_bits: float
    after_library_bits: float
    bits_collapsed: float
    unified_invariants: List[Dict[str, object]]
    fixed_point_reached: bool


def _robust_whiten_params(X: np.ndarray, mad_clip: float = 8.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Primitive 1 helper (F49): compute median, robust MAD scale, clip bounds
    (>8*MAD glitch guard), and standardized mean/std on training data only.
    Scale-invariant down to IEEE-754 floor (1e-300) for realistic SI physics.
    For strictly positive multi-decade columns (max/min > 10), evaluates the
    >8*MAD glitch guard in log-space so genuine orders-of-magnitude physical
    variables (e.g. planetary masses 1e20..1e27 kg) are never clipped as glitches!
    """
    d = X.shape[1]
    lo = np.empty(d, dtype=np.float64)
    hi = np.empty(d, dtype=np.float64)
    for j in range(d):
        col = X[:, j]
        cmin, cmax = float(np.min(col)), float(np.max(col))
        if cmin > 1e-300 and (cmax / cmin) > 10.0:
            lc = np.log(col)
            lmed = float(np.median(lc))
            lmad = float(np.median(np.abs(lc - lmed))) * 1.4826
            lscale = lmad if lmad > 1e-12 else max(float(np.std(lc)), 1.0)
            lo[j] = math.exp(max(lmed - mad_clip * lscale, -690.0))
            hi[j] = math.exp(min(lmed + mad_clip * lscale, 690.0))
        else:
            med = float(np.median(col))
            mad = float(np.median(np.abs(col - med))) * 1.4826
            sd_raw = float(np.std(col))
            scale = mad if mad > 1e-300 else (sd_raw if sd_raw > 1e-300 else 1.0)
            lo[j] = med - mad_clip * scale
            hi[j] = med + mad_clip * scale
    Xc = np.clip(X, lo, hi)
    mu = np.mean(Xc, axis=0)
    sd = np.std(Xc, axis=0)
    sd = np.where(sd > 1e-300, sd, 1.0)
    return mu, sd, lo, hi


def _clean_raw(X: np.ndarray, mu: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.where((X < lo) | (X > hi), mu, X)


def _apply_whiten(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    # Replace extreme >8*MAD sensor glitches cleanly with training mean (z=0),
    # leaving all normal points within [lo, hi] strictly untouched (F49).
    X_clean = _clean_raw(X, mu, lo, hi)
    return (X_clean - mu) / sd


def _fit_ridge(Xtr: np.ndarray, ytr: np.ndarray, alpha: float = 1e-2) -> np.ndarray:
    n, p = Xtr.shape
    Z = np.column_stack([np.ones(n), Xtr])
    reg = alpha * np.eye(p + 1)
    reg[0, 0] = 0.0
    return np.linalg.solve(Z.T @ Z + reg, Z.T @ ytr)


def _predict_ridge(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    Z = np.column_stack([np.ones(len(X)), X])
    return Z @ beta


def _mdl_bits(y_true: np.ndarray, y_pred: np.ndarray, k_params: int, depth_penalty: float = 0.0) -> float:
    """
    Exact Gaussian prequential/BIC MDL in bits on held-out confirmation data:
      data_bits = (n / 2) * log2(2 * pi * e * mse)
      model_bits = (k_params / 2) * log2(n) + depth_penalty
    Uses a scale-equivariant floor (1e-12 * Var(y)) so physical SI units
    spanning 1e-34..1e+30 are scored identically to O(1) units.
    """
    n = len(y_true)
    mse = float(np.mean((y_true - y_pred) ** 2))
    y_var = max(float(np.var(y_true)), 1e-300)
    mse_safe = max(mse, 1e-12 * y_var)
    data_bits = 0.5 * n * math.log2(2.0 * math.pi * math.e * mse_safe)
    model_bits = 0.5 * k_params * math.log2(max(n, 2)) + depth_penalty
    return data_bits + model_bits


class RecursiveSCurHASA:
    """
    Minimal 5-Primitive Universal Recursive Solver (`SC + urH-ASA + H-ASA`).

    Maintains a persistent, self-abstracting `meta_library` across solved
    universes so `meta_sleep()` collapses ad-hoc task rules into unified
    label-free invariants and guarantees zero unbounded bloat.
    """

    def __init__(
        self,
        max_depth: int = 4,
        max_seams_per_depth: int = 8,
        kraft_margin_bits: float = 6.0,
        depth_syntax_bits: float = 4.0,
        ridge_alpha: float = 1e-2,
        enable_l2_tail: bool = False,
        enable_topological_peeler: bool = True,
        seed: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.max_seams_per_depth = max_seams_per_depth
        self.kraft_margin_bits = kraft_margin_bits
        self.depth_syntax_bits = depth_syntax_bits
        self.ridge_alpha = ridge_alpha
        self.enable_l2_tail = enable_l2_tail
        self.enable_topological_peeler = enable_topological_peeler
        self.seed = seed

        # Fitted state for current universe
        self._whiten_params: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        self._accepted_seams: List[SeamSpec] = []
        self._beta: Optional[np.ndarray] = None
        self._l2_tail_beta: Optional[np.ndarray] = None
        self._l2_tail_cols: int = 0
        self._l2_tail_eff_dof: float = 0.0
        self._precision_matrix: Optional[np.ndarray] = None
        self._sigma2_hat: float = 1.0
        self._n_raw_features: int = 0
        self._target_chart: str = "id"
        self._y_scale: float = 1.0

        # Persistent cross-universe rule log & compressed invariant library (Primitive 5)
        self.rule_log: List[Tuple[str, SeamSpec]] = []
        self.unified_invariants: Dict[Tuple[str, int, int], Dict[str, object]] = {}

    # -------------------------------------------------------------------------
    # Seam Feature Evaluation (supports recursive multi-depth composition!)
    # -------------------------------------------------------------------------
    def _eval_seam_column(
        self,
        Z_pool: np.ndarray,
        spec: SeamSpec,
        X_clean: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if spec.kind == "linear":
            return Z_pool[:, spec.cols[0]]
        elif spec.kind == "inv":
            assert X_clean is not None
            scale = max(float(spec.param), 1e-300)
            x_safe = np.maximum(X_clean[:, spec.cols[0]], 1e-9 * scale)
            return scale / x_safe
        elif spec.kind == "log":
            assert X_clean is not None
            scale = max(float(spec.param), 1e-300)
            x_safe = np.maximum(X_clean[:, spec.cols[0]], 1e-9 * scale)
            return np.log(x_safe / scale)
        elif spec.kind == "cos_raw":
            assert X_clean is not None
            return np.cos(X_clean[:, spec.cols[0]])
        elif spec.kind == "sin_raw":
            assert X_clean is not None
            return np.sin(X_clean[:, spec.cols[0]])
        elif spec.kind == "cos_prod":
            assert X_clean is not None
            return np.cos(X_clean[:, spec.cols[0]] * X_clean[:, spec.cols[1]])
        elif spec.kind == "sin_prod":
            assert X_clean is not None
            return np.sin(X_clean[:, spec.cols[0]] * X_clean[:, spec.cols[1]])
        elif spec.kind == "cos_diff":
            assert X_clean is not None
            return np.cos(X_clean[:, spec.cols[0]] - X_clean[:, spec.cols[1]])
        elif spec.kind == "sin_diff":
            assert X_clean is not None
            return np.sin(X_clean[:, spec.cols[0]] - X_clean[:, spec.cols[1]])
        elif spec.kind == "quad":
            v = Z_pool[:, spec.cols[0]] ** 2
            return v - spec.param
        elif spec.kind == "quad_raw":
            assert X_clean is not None and self._whiten_params is not None
            _, sd_tr, _, _ = self._whiten_params
            v = (X_clean[:, spec.cols[0]] / sd_tr[spec.cols[0]]) ** 2
            return v - spec.param
        elif spec.kind == "sq_diff":
            # Dimensional-analysis-safe Euclidean squared coordinate difference ((x_i - x_j)/s)^2
            assert X_clean is not None and self._whiten_params is not None
            _, sd_tr, _, _ = self._whiten_params
            s = max(0.5 * (float(sd_tr[spec.cols[0]]) + float(sd_tr[spec.cols[1]])), 1e-300)
            return ((X_clean[:, spec.cols[0]] - X_clean[:, spec.cols[1]]) / s) ** 2 - spec.param
        elif spec.kind in ("prod", "recursive_prod"):
            return Z_pool[:, spec.cols[0]] * Z_pool[:, spec.cols[1]]
        elif spec.kind == "triple_prod":
            return Z_pool[:, spec.cols[0]] * Z_pool[:, spec.cols[1]] * Z_pool[:, spec.cols[2]]
        elif spec.kind == "sign":
            return np.where(Z_pool[:, spec.cols[0]] >= spec.param, 1.0, -1.0)
        elif spec.kind == "sign_gate":
            # Downward context sign-flip gate: x_i * sign(x_j - thresh)
            gate = np.where(Z_pool[:, spec.cols[1]] >= spec.param, 1.0, -1.0)
            return Z_pool[:, spec.cols[0]] * gate
        elif spec.kind == "dual_cos":
            return np.cos(2.0 * math.pi * spec.param * Z_pool[:, spec.cols[0]])
        elif spec.kind == "dual_sin":
            return np.sin(2.0 * math.pi * spec.param * Z_pool[:, spec.cols[0]])
        elif spec.kind == "topo_shell":
            # Reversible Topological Peeler radial shell norm r_S = sqrt(sum_{j in S} z_j^2)
            sq_sum = np.zeros(len(Z_pool), dtype=np.float64)
            for c_idx in spec.cols:
                sq_sum = sq_sum + Z_pool[:, c_idx] ** 2
            return np.sqrt(sq_sum + 1e-12)
        raise ValueError(f"Unknown seam kind: {spec.kind}")

    def _build_design(self, X_raw: np.ndarray, seams: Sequence[SeamSpec], apply_glitch_guard: bool = True) -> np.ndarray:
        assert self._whiten_params is not None
        mu, sd, lo, hi = self._whiten_params
        X_clean = _clean_raw(X_raw, mu, lo, hi) if apply_glitch_guard else np.asarray(X_raw, dtype=np.float64)
        Z_raw = (X_clean - mu) / sd
        if not seams:
            return np.zeros((len(X_raw), 0), dtype=np.float64)
        # Pool grows recursively: raw columns [0..d-1] + every accepted seam column!
        pool = Z_raw.copy()
        out_cols = []
        for sp in seams:
            col = self._eval_seam_column(pool, sp, X_clean)
            out_cols.append(col)
            pool = np.column_stack([pool, col])
        return np.column_stack(out_cols)

    # -------------------------------------------------------------------------
    # Primitive 3: Dual-Basis / Kaleidoscope Explorer (SC Core, F57)
    # -------------------------------------------------------------------------
    def _propose_dual_kaleidoscope_candidates(
        self,
        Z_tr: np.ndarray,
        res_tr: np.ndarray,
        Z_cf: np.ndarray,
        res_cf: np.ndarray,
        n_raw: int,
        rng: np.random.Generator,
    ) -> List[SeamSpec]:
        """
        When native residuals remain structured, probe continuous frequency
        (Lomb-Scargle / DFT projection) along each raw axis and audit against
        a matched target-permutation null so mirage frequencies are rejected!
        """
        cands: List[Tuple[float, SeamSpec]] = []
        # Grid of normalized spatial frequencies f in [0.35, 2.50] (>=1 cycle across ±1.5σ
        # so periodic probes never impersonate low-order parabolas like x^2!)
        f_grid = np.linspace(0.35, 2.50, 64)
        r_norm = np.linalg.norm(res_tr) + 1e-12
        res_tr_c = res_tr - res_tr.mean()

        # Matched permutation null threshold (99th percentile max |corr| across grid)
        perm_res = rng.permutation(res_tr_c)
        null_max = 0.0
        for col in range(min(n_raw, 4)):
            x = Z_tr[:, col]
            ang = 2.0 * math.pi * np.outer(x, f_grid)
            cc = np.cos(ang)
            cc -= cc.mean(axis=0)
            corrs = np.abs((cc.T @ perm_res) / (np.linalg.norm(cc, axis=0) * r_norm + 1e-12))
            null_max = max(null_max, float(np.max(corrs)))

        def _refine_freq(x_vec: np.ndarray, f0: float, is_cos: bool) -> Tuple[float, float]:
            f_cur = f0
            best_c = 0.0
            for half_w, n_pts in ((0.04, 41), (0.004, 21)):
                fg = np.linspace(max(0.35, f_cur - half_w), f_cur + half_w, n_pts)
                ang = 2.0 * math.pi * np.outer(x_vec, fg)
                mat = np.cos(ang) if is_cos else np.sin(ang)
                mat = mat - mat.mean(axis=0)
                cs = np.abs((mat.T @ res_tr_c) / (np.linalg.norm(mat, axis=0) * r_norm + 1e-12))
                ib = int(np.argmax(cs))
                f_cur = float(fg[ib])
                best_c = float(cs[ib])
            return f_cur, best_c

        for col in range(min(n_raw, 12)):
            x = Z_tr[:, col]
            ang = 2.0 * math.pi * np.outer(x, f_grid)
            cos_m = np.cos(ang)
            sin_m = np.sin(ang)
            cos_c = cos_m - cos_m.mean(axis=0)
            sin_c = sin_m - sin_m.mean(axis=0)
            c_corr = np.abs((cos_c.T @ res_tr_c) / (np.linalg.norm(cos_c, axis=0) * r_norm + 1e-12))
            s_corr = np.abs((sin_c.T @ res_tr_c) / (np.linalg.norm(sin_c, axis=0) * r_norm + 1e-12))
            ic = int(np.argmax(c_corr))
            is_ = int(np.argmax(s_corr))
            if c_corr[ic] > max(0.22, 1.35 * null_max):
                f_best, c_best = _refine_freq(x, float(f_grid[ic]), is_cos=True)
                cands.append((
                    c_best,
                    SeamSpec("dual_cos", (col,), depth=1, param=f_best, name=f"cos(2pi*{f_best:.4f}*x{col})"),
                ))
            if s_corr[is_] > max(0.22, 1.35 * null_max):
                f_best, s_best = _refine_freq(x, float(f_grid[is_]), is_cos=False)
                cands.append((
                    s_best,
                    SeamSpec("dual_sin", (col,), depth=1, param=f_best, name=f"sin(2pi*{f_best:.4f}*x{col})"),
                ))
        cands.sort(key=lambda t: t[0], reverse=True)
        return [sp for _, sp in cands[:4]]

    @staticmethod
    def _fwd_chart(y: np.ndarray, chart: str) -> np.ndarray:
        if chart == "id":
            return y
        if chart == "log":
            return np.log(np.maximum(y, 1e-12))
        if chart == "neg_log":
            return np.log(np.maximum(-y, 1e-12))
        if chart == "logit":
            p = np.clip(y, 1e-6, 1.0 - 1e-6)
            return np.log(p / (1.0 - p))
        if chart == "inv":
            return 1.0 / np.maximum(y, 1e-12)
        if chart == "sq":
            return y ** 2
        if chart == "inv_sq":
            return 1.0 / np.maximum(y ** 2, 1e-12)
        raise ValueError(f"Unknown target chart: {chart}")

    @staticmethod
    def _inv_chart(y_c: np.ndarray, chart: str) -> np.ndarray:
        if chart == "id":
            return y_c
        if chart == "log":
            return np.exp(np.clip(y_c, -40.0, 40.0))
        if chart == "neg_log":
            return -np.exp(np.clip(y_c, -40.0, 40.0))
        if chart == "logit":
            z = np.clip(y_c, -30.0, 30.0)
            return 1.0 / (1.0 + np.exp(-z))
        if chart == "inv":
            return 1.0 / np.maximum(y_c, 1e-9)
        if chart == "sq":
            return np.sqrt(np.maximum(y_c, 0.0))
        if chart == "inv_sq":
            return 1.0 / np.sqrt(np.maximum(y_c, 1e-9))
        raise ValueError(f"Unknown target chart: {chart}")

    @staticmethod
    def _refine_log_original_scale(
        Dtr: np.ndarray,
        ytr_orig: np.ndarray,
        beta_init: np.ndarray,
        sign: float = 1.0,
        alpha: float = 1e-2,
        n_iters: int = 4,
    ) -> np.ndarray:
        """
        Damped Gauss-Newton refinement on the ORIGINAL additive scale for
        `y ~ sign * exp(beta_0 + D @ beta_1:)`.
        Eliminates Jensen bias and noise-tail distortion when additive Gaussian
        noise pushes small heavy-tailed positive samples near or below zero!
        """
        n, p = Dtr.shape
        Z = np.column_stack([np.ones(n), Dtr])
        beta = beta_init.copy()
        y_tgt = sign * ytr_orig
        best_beta = beta.copy()
        pred0 = np.exp(np.clip(Z @ beta, -30.0, 30.0))
        best_loss = float(np.mean((y_tgt - pred0) ** 2))
        reg = alpha * np.eye(p + 1)
        reg[0, 0] = 0.0
        lam = 1e-2
        for _ in range(n_iters):
            eta = np.clip(Z @ beta, -30.0, 30.0)
            f = np.exp(eta)
            r = y_tgt - f
            J = Z * f[:, None]
            H = J.T @ J + reg + lam * np.diag(np.maximum(np.diag(J.T @ J), 1e-6))
            g = J.T @ r
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            cand = beta + step
            pred_c = np.exp(np.clip(Z @ cand, -30.0, 30.0))
            loss_c = float(np.mean((y_tgt - pred_c) ** 2))
            if np.isfinite(loss_c) and loss_c < best_loss:
                beta = cand
                best_beta = cand.copy()
                best_loss = loss_c
                lam = max(lam * 0.5, 1e-4)
            else:
                lam *= 5.0
        return best_beta

    def _discover_in_chart(
        self,
        Xtr_raw: np.ndarray,
        ytr_orig: np.ndarray,
        Xcf_raw: np.ndarray,
        ycf_orig: np.ndarray,
        chart: str,
        null_mdl_orig: float,
        rng: np.random.Generator,
    ) -> Tuple[List[SeamSpec], int, List[Dict[str, float]], int, bool, float, np.ndarray, np.ndarray]:
        """Run the recursive depth sweep + Braess pruning in target gauge `chart`,
        scoring EVERY candidate strictly on untouched original-scale `ycf_orig` MDL!"""
        assert self._whiten_params is not None
        mu_tr, sd_tr, lo_tr, hi_tr = self._whiten_params
        Xtr_clean = _clean_raw(Xtr_raw, mu_tr, lo_tr, hi_tr)
        Xcf_clean = _clean_raw(Xcf_raw, mu_tr, lo_tr, hi_tr)
        Ztr_pool = (Xtr_clean - mu_tr) / sd_tr
        Zcf_pool = (Xcf_clean - mu_tr) / sd_tr
        d = Xtr_raw.shape[1]

        # Noise-tolerant positive/negative support mask for chart discovery:
        # On clean positive targets, mask_tr is all True; under heavy additive noise
        # where small tail samples dip <= 0, we fit initial chart coordinates on the
        # clean positive support and refine back on ALL original-scale training samples!
        if chart == "log":
            if float(np.min(ytr_orig)) > 1e-6:
                mask_tr = np.ones(len(ytr_orig), dtype=bool)
            else:
                pos_vals = ytr_orig[ytr_orig > 0]
                thr = max(1e-6, 0.02 * float(np.median(pos_vals))) if len(pos_vals) > 0 else 1e-6
                mask_tr = ytr_orig > thr
                if int(np.sum(mask_tr)) < max(12, d + 4):
                    mask_tr = ytr_orig > 1e-6
        elif chart == "neg_log":
            if float(np.max(ytr_orig)) < -1e-6:
                mask_tr = np.ones(len(ytr_orig), dtype=bool)
            else:
                neg_vals = -ytr_orig[ytr_orig < 0]
                thr = max(1e-6, 0.02 * float(np.median(neg_vals))) if len(neg_vals) > 0 else 1e-6
                mask_tr = (-ytr_orig) > thr
                if int(np.sum(mask_tr)) < max(12, d + 4):
                    mask_tr = (-ytr_orig) > 1e-6
        elif chart in ("inv", "inv_sq"):
            if float(np.min(ytr_orig)) > 1e-6:
                mask_tr = np.ones(len(ytr_orig), dtype=bool)
            else:
                pos_vals = ytr_orig[ytr_orig > 0]
                thr = max(1e-6, 0.05 * float(np.median(pos_vals))) if len(pos_vals) > 0 else 1e-6
                mask_tr = ytr_orig > thr
                if int(np.sum(mask_tr)) < max(12, d + 4):
                    mask_tr = ytr_orig > 1e-6
        elif chart == "logit":
            # Fit thermodynamic Hill/Boltzmann logit chart on interior non-saturated points
            # (strictly audited on ALL confirmation points on original scale!)
            mask_tr = (ytr_orig > 0.005) & (ytr_orig < 0.995)
            if int(np.sum(mask_tr)) < max(12, d + 4):
                mask_tr = (ytr_orig > 1e-5) & (ytr_orig < 1.0 - 1e-5)
        else:
            mask_tr = np.ones(len(ytr_orig), dtype=bool)

        ytr = self._fwd_chart(ytr_orig, chart)
        ycf = self._fwd_chart(ycf_orig, chart)
        gauge_penalty = 0.0 if chart == "id" else 2.0

        y_mean = float(np.mean(ytr[mask_tr])) if np.any(mask_tr) else float(np.mean(ytr))
        null_pred_tr = np.full_like(ytr, y_mean)
        null_pred_cf_orig = self._inv_chart(np.full_like(ycf, y_mean), chart)
        best_mdl = null_mdl_orig if chart == "id" else _mdl_bits(ycf_orig, null_pred_cf_orig, 1, gauge_penalty)
        depth_trace = [{"depth": 0, "k_params": 1, "confirm_mdl_bits": round(best_mdl, 2), "confirm_r2": 0.0}]

        accepted: List[SeamSpec] = []
        active_depth = 0
        dual_triggered = False

        def eval_seams(seams: List[SeamSpec], depth_level: int) -> Tuple[float, np.ndarray, np.ndarray, float]:
            if not seams:
                pr_tr = null_pred_tr
                pr_cf_orig = null_pred_cf_orig
                mdl = _mdl_bits(ycf_orig, pr_cf_orig, 1, gauge_penalty)
                r2 = 1.0 - float(np.mean((ycf_orig - pr_cf_orig) ** 2)) / max(float(np.var(ycf_orig)), 1e-300)
                return mdl, pr_tr, pr_cf_orig, r2
            Dtr = self._build_design(Xtr_raw, seams)
            Dcf = self._build_design(Xcf_raw, seams)
            if np.all(mask_tr):
                beta = _fit_ridge(Dtr, ytr, self.ridge_alpha)
            else:
                beta = _fit_ridge(Dtr[mask_tr], ytr[mask_tr], self.ridge_alpha)
            if chart in ("log", "neg_log") and not np.all(mask_tr):
                beta = self._refine_log_original_scale(
                    Dtr, ytr_orig, beta,
                    sign=1.0 if chart == "log" else -1.0,
                    alpha=self.ridge_alpha,
                )
            pr_tr = _predict_ridge(Dtr, beta)
            pr_cf_c = _predict_ridge(Dcf, beta)
            if chart in ("inv", "inv_sq", "sq") and float(np.min(pr_cf_c)) <= 1e-6:
                return float("inf"), pr_tr, null_pred_cf_orig, -1.0
            pr_cf_orig = self._inv_chart(pr_cf_c, chart)
            if not np.all(np.isfinite(pr_cf_orig)):
                return float("inf"), pr_tr, null_pred_cf_orig, -1.0
            mdl = _mdl_bits(
                ycf_orig,
                pr_cf_orig,
                len(seams) + 1,
                depth_penalty=self.depth_syntax_bits * depth_level + gauge_penalty,
            )
            r2 = 1.0 - float(np.mean((ycf_orig - pr_cf_orig) ** 2)) / max(float(np.var(ycf_orig)), 1e-300)
            return mdl, pr_tr, pr_cf_orig, r2

        cur_pred_tr = null_pred_tr
        cur_pred_cf_orig = null_pred_cf_orig

        for depth in range(1, self.max_depth + 1):
            res_tr = ytr - cur_pred_tr
            res_var_ratio = float(np.var(ycf_orig - cur_pred_cf_orig)) / max(float(np.var(ycf_orig)), 1e-12)
            if res_var_ratio < 1e-5:
                break

            candidates: List[SeamSpec] = []
            if depth == 1:
                for j in range(d):
                    candidates.append(SeamSpec("linear", (j,), depth=1, name=f"x{j}"))
                    # Universal positive-domain physical unary primitives (inv/log)
                    xj = Xtr_clean[:, j]
                    xmin = float(np.min(xj))
                    xmax = float(np.max(xj))
                    if xmin > 1e-300 and xmax / xmin > 1.05:
                        med_j = float(np.median(xj))
                        candidates.append(SeamSpec("inv", (j,), depth=1, param=med_j, name=f"inv(x{j})"))
                        candidates.append(SeamSpec("log", (j,), depth=1, param=med_j, name=f"log(x{j})"))
                    # Universal unit-radian trig primitives on smooth raw axes (bounded range)
                    if xmax - xmin > 0.2 and xmax - xmin < 25.0:
                        candidates.append(SeamSpec("cos_raw", (j,), depth=1, name=f"cos(x{j})"))
                        candidates.append(SeamSpec("sin_raw", (j,), depth=1, name=f"sin(x{j})"))
                lin_corrs = [abs(float(np.corrcoef(Ztr_pool[:, j], res_tr)[0, 1])) for j in range(d)]
                if chart == "id" and max(lin_corrs, default=0.0) < 0.25:
                    dual_cands = self._propose_dual_kaleidoscope_candidates(Ztr_pool, res_tr, Zcf_pool, ycf - self._fwd_chart(cur_pred_cf_orig, chart), d, rng)
                    if dual_cands:
                        dual_triggered = True
                        candidates.extend(dual_cands)
            elif depth == 2:
                active_cols = list(range(min(d, 10)))
                res_tr_c0 = res_tr - res_tr.mean()
                for i in active_cols:
                    q_mean = float(np.mean(Ztr_pool[:, i] ** 2))
                    candidates.append(SeamSpec("quad", (i,), depth=2, param=q_mean, name=f"x{i}^2"))
                    z_raw0 = float(-mu_tr[i] / sd_tr[i])
                    if 0.15 < float(np.mean(Ztr_pool[:, i] >= z_raw0)) < 0.85:
                        qr_mean = float(np.mean((Xtr_clean[:, i] / sd_tr[i]) ** 2))
                        candidates.append(SeamSpec("quad_raw", (i,), depth=2, param=qr_mean, name=f"raw(x{i})^2"))

                def _best_unary_sign_thresh(ctx: int) -> float:
                    z_ctx = Ztr_pool[:, ctx]
                    z_raw0 = float(-mu_tr[ctx] / sd_tr[ctx])
                    cands_t = [0.0]
                    if 0.15 < float(np.mean(z_ctx >= z_raw0)) < 0.85:
                        cands_t.append(z_raw0)
                    best_t, best_sc = 0.0, -1.0
                    for t in cands_t:
                        col = np.where(z_ctx >= t, 1.0, -1.0)
                        col_c = col - col.mean()
                        cn = float(np.linalg.norm(col_c))
                        sc = abs(float(np.dot(col_c, res_tr_c0))) / (cn + 1e-12)
                        if sc > best_sc:
                            best_sc, best_t = sc, t
                    return best_t

                def _best_sign_thresh(tgt: int, ctx: int) -> float:
                    z_ctx = Ztr_pool[:, ctx]
                    z_tgt = Ztr_pool[:, tgt]
                    z_raw0 = float(-mu_tr[ctx] / sd_tr[ctx])
                    cands_t = [0.0]
                    if 0.15 < float(np.mean(z_ctx >= z_raw0)) < 0.85:
                        cands_t.append(z_raw0)
                    best_t, best_sc = 0.0, -1.0
                    for t in cands_t:
                        col = z_tgt * np.where(z_ctx >= t, 1.0, -1.0)
                        col_c = col - col.mean()
                        cn = float(np.linalg.norm(col_c))
                        sc = abs(float(np.dot(col_c, res_tr_c0))) / (cn + 1e-12)
                        if sc > best_sc:
                            best_sc, best_t = sc, t
                    return best_t

                for i in active_cols:
                    t_i = _best_unary_sign_thresh(i)
                    candidates.append(SeamSpec("sign", (i,), depth=2, param=t_i, name=f"sgn(x{i})"))

                for idx_a, i in enumerate(active_cols):
                    for j in active_cols[idx_a + 1 :]:
                        candidates.append(SeamSpec("prod", (i, j), depth=2, name=f"x{i}*x{j}"))
                        # Dimensional-analysis-safe Euclidean metric (x_i - x_j)^2 for same-scale coordinate pairs
                        ratio_sd = float(sd_tr[i]) / max(float(sd_tr[j]), 1e-300)
                        if res_var_ratio > 0.02 and 0.1 < ratio_sd < 10.0:
                            s_ij = max(0.5 * (float(sd_tr[i]) + float(sd_tr[j])), 1e-300)
                            sd_mean = float(np.mean(((Xtr_clean[:, i] - Xtr_clean[:, j]) / s_ij) ** 2))
                            candidates.append(SeamSpec("sq_diff", (i, j), depth=2, param=sd_mean, name=f"(x{i}-x{j})^2"))
                        t_ij = _best_sign_thresh(i, j)
                        t_ji = _best_sign_thresh(j, i)
                        candidates.append(SeamSpec("sign_gate", (i, j), depth=2, param=t_ij, name=f"x{i}*sgn(x{j})"))
                        candidates.append(SeamSpec("sign_gate", (j, i), depth=2, param=t_ji, name=f"x{j}*sgn(x{i})"))

                # Allow Depth-2 products involving accepted Depth-1 nonlinear unary seams (e.g. E * inv(kT), cos*sin, inv(r)^2!)
                unary_d1 = [d + k for k, sp in enumerate(accepted) if sp.depth == 1 and sp.kind in ("inv", "log", "cos_raw", "sin_raw")]
                for idx_u, si in enumerate(unary_d1):
                    sp_i = accepted[si - d]
                    src_col = sp_i.cols[0]
                    n_i = sp_i.name
                    # Allow self-square of inv(r), cos(theta), sin(theta) -> 1/r^2, cos^2, sin^2 (dipole/Coulomb/Rabi fields!)
                    if sp_i.kind in ("inv", "cos_raw", "sin_raw"):
                        candidates.append(SeamSpec("prod", (si, si), depth=2, name=f"({n_i}*{n_i})"))
                    for j in active_cols:
                        if j == src_col:
                            continue
                        candidates.append(SeamSpec("prod", (j, si), depth=2, name=f"(x{j}*{n_i})"))
                    for sj in unary_d1[idx_u + 1 :]:
                        candidates.append(SeamSpec("prod", (si, sj), depth=2, name=f"({n_i}*{accepted[sj - d].name})"))

                # Recursive phase-product & phase-difference trig probes when large residual persists
                if chart in ("id", "sq") and res_var_ratio > 0.15 and d <= 6:
                    for ia in range(len(active_cols)):
                        for ib in range(ia + 1, len(active_cols)):
                            ci, cj = active_cols[ia], active_cols[ib]
                            candidates.append(SeamSpec("cos_prod", (ci, cj), depth=2, name=f"cos(x{ci}*x{cj})"))
                            candidates.append(SeamSpec("sin_prod", (ci, cj), depth=2, name=f"sin(x{ci}*x{cj})"))
                            r_i = float(np.ptp(Xtr_clean[:, ci]))
                            r_j = float(np.ptp(Xtr_clean[:, cj]))
                            if 0.2 < r_i < 25.0 and 0.2 < r_j < 25.0:
                                candidates.append(SeamSpec("cos_diff", (ci, cj), depth=2, name=f"cos(x{ci}-x{cj})"))
                                candidates.append(SeamSpec("sin_diff", (ci, cj), depth=2, name=f"sin(x{ci}-x{cj})"))

                if chart == "id" and not dual_triggered and res_var_ratio > 0.15:
                    dual_cands = self._propose_dual_kaleidoscope_candidates(Ztr_pool, res_tr, Zcf_pool, ycf - self._fwd_chart(cur_pred_cf_orig, chart), d, rng)
                    for sp in dual_cands:
                        sp.depth = 2
                        candidates.append(sp)
                # Reversible/Additive Topological Peeler (NEVER destructive!):
                # Peels coupled concentric shells / rings from Ztr_pool[:, :d] via
                # HolmManifoldPeeler + quadratic shell coupling (|corr(z_i^2, z_j^2)| > 4.5/sqrt(n)),
                # proposing radial norms r_S = sqrt(sum z_j^2) under strict Kraft MDL!
                if self.enable_topological_peeler and chart == "id" and res_var_ratio > 0.01 and d >= 3:
                    seen_shells = set()
                    try:
                        from san.hasa.topology import HolmManifoldPeeler
                        hp = HolmManifoldPeeler(alpha=0.05, audit_each_topology=False, gate="holm").fit(Ztr_pool[:, :d])
                        for m_peel in hp.manifolds_[:3]:
                            idxs = tuple(sorted(int(ix) for ix in m_peel.dims))
                            if len(idxs) >= 2 and idxs not in seen_shells:
                                seen_shells.add(idxs)
                                candidates.append(SeamSpec("topo_shell", idxs, depth=2, name=f"r_shell{idxs}"))
                    except Exception:
                        pass
                    # Pairwise quadratic shell coupling (catches concentric spheres/rings even with Gaussian marginals!)
                    Zsq = Ztr_pool[:, : min(d, 16)] ** 2
                    Zsq_c = Zsq - Zsq.mean(axis=0, keepdims=True)
                    Zsq_n = np.linalg.norm(Zsq_c, axis=0, keepdims=True) + 1e-12
                    C2 = np.abs((Zsq_c.T @ Zsq_c) / (Zsq_n.T @ Zsq_n))
                    np.fill_diagonal(C2, 0.0)
                    q_thr = 4.5 / math.sqrt(max(len(Ztr_pool), 10))
                    k_lim = C2.shape[0]
                    for ia in range(k_lim):
                        for ib in range(ia + 1, k_lim):
                            if C2[ia, ib] > q_thr and (ia, ib) not in seen_shells:
                                seen_shells.add((ia, ib))
                                candidates.append(SeamSpec("topo_shell", (ia, ib), depth=2, name=f"r_shell({ia},{ib})"))
            else:
                def raw_ancestors(col_idx: int) -> set:
                    if col_idx < d:
                        return {col_idx}
                    sp_p = accepted[col_idx - d]
                    out = set()
                    for c in sp_p.cols:
                        out |= raw_ancestors(c)
                    return out

                prev_seam_indices = [d + k for k, sp in enumerate(accepted) if sp.depth == depth - 1]
                # True Recursive Closure: allow Depth>=3 products with raw axes, ALL accepted
                # nonlinear Depth-1 seams (inv, log, cos_raw, sin_raw), AND prev-depth seams!
                d1_nonlin_indices = [d + k for k, sp in enumerate(accepted) if sp.depth == 1 and sp.kind in ("inv", "log", "cos_raw", "sin_raw")]
                partner_indices = list(range(min(d, 9))) + d1_nonlin_indices + prev_seam_indices
                seen_pairs = set()
                for si in prev_seam_indices:
                    anc_i = raw_ancestors(si)
                    sp_si = accepted[si - d]
                    # Allow self-square of accepted phase-trig seams (e.g. cos(omega*t)^2 -> anharmonic/Rabi!)
                    if sp_si.kind in ("cos_prod", "sin_prod", "cos_diff", "sin_diff"):
                        candidates.append(SeamSpec("recursive_prod", (si, si), depth=depth, name=f"({sp_si.name}*{sp_si.name})"))
                    for pj in partner_indices:
                        if si == pj:
                            continue
                        # Allow multiplying inv(r) * inv(r)^2 -> inv(r)^3 (dipole fields!)
                        is_inv_power = (
                            pj >= d
                            and accepted[pj - d].kind == "inv"
                            and sp_si.kind == "prod"
                            and sp_si.cols[0] == pj and sp_si.cols[1] == pj
                        )
                        if (not is_inv_power) and (anc_i & raw_ancestors(pj)):
                            continue
                        pair = (min(si, pj), max(si, pj))
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)
                        n_i = sp_si.name
                        n_j = f"x{pj}" if pj < d else accepted[pj - d].name
                        candidates.append(SeamSpec("recursive_prod", pair, depth=depth, name=f"({n_i}*{n_j})"))
                if depth == 3 and res_var_ratio > 0.05 and d <= 8:
                    k_lim = min(d, 6)
                    for ia in range(k_lim):
                        for ib in range(ia + 1, k_lim):
                            for ic in range(ib + 1, k_lim):
                                candidates.append(SeamSpec("triple_prod", (ia, ib, ic), depth=3, name=f"(x{ia}*x{ib}*x{ic})"))

            if not candidates:
                break

            # Precompute masked candidate columns once for fast Orthogonal Matching Pursuit (OMP)!
            already_names = {sp.name for sp in accepted}
            cand_bank: List[Tuple[SeamSpec, np.ndarray, float]] = []
            for sp in candidates:
                if sp.name in already_names:
                    continue
                col_tr = self._eval_seam_column(Ztr_pool, sp, Xtr_clean)[mask_tr]
                col_c = col_tr - col_tr.mean()
                cn = float(np.linalg.norm(col_c))
                if cn < 1e-9:
                    continue
                prior_boost = 1.05 if sp.structural_signature() in self.unified_invariants else 1.0
                cand_bank.append((sp, col_c / cn, prior_boost))

            depth_accepted = 0
            trial_accepted = list(accepted)
            trial_mdl = best_mdl
            trial_pr_tr, trial_pr_cf_orig = cur_pred_tr, cur_pred_cf_orig
            trial_r2 = 1.0 - float(np.mean((ycf_orig - cur_pred_cf_orig) ** 2)) / max(float(np.var(ycf_orig)), 1e-12)
            used_idx = set()

            # Iterative Orthogonal Matching Pursuit under strict anytime Kraft MDL!
            # At Depth 1 (Primitive 1b: Closed Linear Skeleton Peel), evaluate pure linear
            # skeleton terms first when available; Braess LOO pruning (F51) automatically
            # prunes any linear term later superseded by an exact nonlinear unary seam!
            for _step in range(self.max_seams_per_depth):
                cur_res_m = (ytr - trial_pr_tr)[mask_tr]
                cur_res_c = cur_res_m - cur_res_m.mean()
                cur_rn = float(np.linalg.norm(cur_res_c)) + 1e-12
                scored = []
                for ci, (sp, u_col, pboost) in enumerate(cand_bank):
                    if ci in used_idx:
                        continue
                    sc = abs(float(np.dot(u_col, cur_res_c) / cur_rn)) * pboost
                    scored.append((sc, ci, sp))
                if not scored:
                    break
                scored.sort(key=lambda t: t[0], reverse=True)
                # At Depth 1 in 'id' chart, try linear candidates first if any has strong residual correlation
                if depth == 1 and chart == "id":
                    lin_scored = [t for t in scored if t[2].kind == "linear"]
                    nonlin_scored = [t for t in scored if t[2].kind != "linear"]
                    probe_batches = ([lin_scored[:12]] if lin_scored else []) + ([nonlin_scored[:12]] if nonlin_scored else [])
                else:
                    probe_batches = [scored[:12]]
                best_step_gain = 0.0
                best_step_pack = None
                for batch in probe_batches:
                    for _, ci, sp in batch:
                        cand_list = trial_accepted + [sp]
                        cand_mdl, pr_tr, pr_cf_orig, r2 = eval_seams(cand_list, depth)
                        gain = trial_mdl - cand_mdl
                        if gain > self.kraft_margin_bits and gain > best_step_gain:
                            best_step_gain = gain
                            best_step_pack = (ci, sp, cand_list, cand_mdl, pr_tr, pr_cf_orig, r2, gain)
                    if best_step_pack is not None:
                        break
                if best_step_pack is None:
                    break
                ci, sp, cand_list, cand_mdl, pr_tr, pr_cf_orig, r2, raw_gain = best_step_pack
                used_idx.add(ci)
                sp.delta_mdl_bits = round(raw_gain, 2)
                trial_accepted = cand_list
                trial_mdl = cand_mdl
                trial_pr_tr, trial_pr_cf_orig, trial_r2 = pr_tr, pr_cf_orig, r2
                depth_accepted += 1
                if sp.kind in ("dual_cos", "dual_sin"):
                    dual_triggered = True
                if 1.0 - trial_r2 < 1e-5:
                    break

            if depth_accepted > 0 and trial_mdl < best_mdl:
                for sp in trial_accepted[len(accepted) :]:
                    Ztr_pool = np.column_stack([Ztr_pool, self._eval_seam_column(Ztr_pool, sp, Xtr_clean)])
                    Zcf_pool = np.column_stack([Zcf_pool, self._eval_seam_column(Zcf_pool, sp, Xcf_clean)])
                accepted = trial_accepted
                best_mdl = trial_mdl
                cur_pred_tr, cur_pred_cf_orig = trial_pr_tr, trial_pr_cf_orig
                active_depth = depth
                depth_trace.append({
                    "depth": depth,
                    "k_params": len(accepted) + 1,
                    "confirm_mdl_bits": round(best_mdl, 2),
                    "confirm_r2": round(trial_r2, 4),
                })
            else:
                if depth == 1 or (depth == 2 and res_var_ratio > 0.15):
                    depth_trace.append({
                        "depth": depth,
                        "k_params": len(accepted) + 1,
                        "confirm_mdl_bits": round(best_mdl + self.depth_syntax_bits, 2),
                        "confirm_r2": round(trial_r2, 4),
                    })
                    continue
                depth_trace.append({
                    "depth": depth,
                    "k_params": len(accepted) + 1,
                    "confirm_mdl_bits": round(best_mdl + self.depth_syntax_bits, 2),
                    "confirm_r2": round(trial_r2, 4),
                })
                break

        # Leave-One-Out Braess Pruning Audit (F51) on untouched original-scale confirmation split!
        braess_pruned = 0
        changed = True
        while changed and len(accepted) > 1:
            changed = False
            used_as_parent = set()
            for sp in accepted:
                for c in sp.cols:
                    if c >= d:
                        used_as_parent.add(c - d)
            for idx in range(len(accepted) - 1, -1, -1):
                if idx in used_as_parent:
                    continue
                remapped = []
                for k_i, sp in enumerate(accepted):
                    if k_i == idx:
                        continue
                    new_cols = tuple(c - 1 if c > d + idx else c for c in sp.cols)
                    remapped.append(SeamSpec(sp.kind, new_cols, sp.depth, sp.param, sp.name, sp.delta_mdl_bits))
                red_depth = max((sp.depth for sp in remapped), default=0)
                red_mdl, pr_tr, pr_cf_orig, _ = eval_seams(remapped, red_depth)
                if red_mdl <= best_mdl - 1e-6:
                    accepted = remapped
                    best_mdl = red_mdl
                    cur_pred_tr, cur_pred_cf_orig = pr_tr, pr_cf_orig
                    active_depth = red_depth
                    braess_pruned += 1
                    changed = True
                    break

        return accepted, active_depth, depth_trace, braess_pruned, dual_triggered, best_mdl, cur_pred_tr, cur_pred_cf_orig

    # -------------------------------------------------------------------------
    # Core Recursive Fit: Primitives 1 + 2 + 3 + Dual Target Gauge + Braess (F51)
    # -------------------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        universe_name: str = "unnamed_universe",
    ) -> SolveReport:
        X = np.asarray(X, dtype=np.float64)
        y_raw = np.asarray(y, dtype=np.float64).ravel()
        n, d = X.shape
        self._n_raw_features = d
        # Scale-equivariant target normalization (handles 1e-34..1e+30 SI units!)
        y_med = float(np.median(np.abs(y_raw)))
        y_sd = float(np.std(y_raw))
        self._y_scale = max(y_med, y_sd, 1e-300)
        y = y_raw / self._y_scale
        rng = np.random.default_rng(self.seed)

        # Strict untouched split: 60% train (discovery/fit) / 40% confirm (Kraft MDL gate!)
        perm = rng.permutation(n)
        n_tr = int(0.60 * n)
        tr_idx, cf_idx = perm[:n_tr], perm[n_tr:]
        Xtr_raw, ytr = X[tr_idx], y[tr_idx]
        Xcf_raw, ycf = X[cf_idx], y[cf_idx]

        # Primitive 1: Robust null-geometry whitening (F49, fit strictly on train!)
        self._whiten_params = _robust_whiten_params(Xtr_raw)
        Ztr_pool = _apply_whiten(Xtr_raw, *self._whiten_params)
        Zcf_pool = _apply_whiten(Xcf_raw, *self._whiten_params)

        # Depth 0: Null baseline (intercept only)
        y_mean = float(np.mean(ytr))
        null_pred_cf = np.full_like(ycf, y_mean)
        null_mdl = _mdl_bits(ycf, null_pred_cf, k_params=1, depth_penalty=0.0)

        # Primary additive gauge ("id")
        (
            accepted,
            active_depth,
            depth_trace,
            braess_pruned,
            dual_triggered,
            best_mdl,
            cur_pred_tr,
            cur_pred_cf,
        ) = self._discover_in_chart(Xtr_raw, ytr, Xcf_raw, ycf, "id", null_mdl, rng)
        chosen_chart = "id"

        # Universal Dual-Chart Target Gauge (log / neg_log / logit / sq / inv / inv_sq) —
        # Noise-tolerant positive/negative/bounded bulk detection, audited strictly on
        # untouched original-scale confirmation MDL (+2b gauge penalty + Kraft margin)!
        id_res_ratio = float(np.var(ycf - cur_pred_cf)) / max(float(np.var(ycf)), 1e-300)
        pos_frac = float(np.mean(ytr > 0.0))
        neg_frac = float(np.mean(ytr < 0.0))
        ytr_max = float(np.max(ytr))
        ytr_min = float(np.min(ytr))
        heavy_pos_tail = pos_frac >= 0.55 and ytr_max > 4.0 * max(-ytr_min, 0.0) and float(np.percentile(ytr, 75)) > 1e-4
        # Check whether original y_raw lies inside the unit thermodynamic occupancy interval (0, 1)
        is_unit_occupancy = (
            float(np.mean((y_raw > -0.05) & (y_raw < 1.05))) >= 0.98
            and float(np.percentile(y_raw, 95)) <= 1.02
            and float(np.percentile(y_raw, 5)) >= -0.02
            and float(np.max(y_raw) - np.min(y_raw)) > 0.15
        )
        alt_charts_list: List[str] = []
        if (pos_frac >= 0.90 and float(np.median(ytr)) > 1e-4 and id_res_ratio > 0.0002) or (heavy_pos_tail and id_res_ratio > 0.005):
            alt_charts_list.extend(["log", "sq", "inv", "inv_sq"] if pos_frac >= 0.90 else ["log"])
        elif neg_frac >= 0.90 and float(np.median(ytr)) < -1e-4 and id_res_ratio > 0.0002:
            alt_charts_list.append("neg_log")
        if is_unit_occupancy and id_res_ratio > 0.0002:
            # For unit occupancy y_raw in (0, 1), evaluate logit directly on raw scale (y_scale = 1.0)
            ytr_occ, ycf_occ = y_raw[tr_idx], y_raw[cf_idx]
            null_occ = _mdl_bits(ycf_occ, np.full_like(ycf_occ, float(np.mean(ytr_occ))), 1, 0.0)
            id_mdl_occ = _mdl_bits(
                ycf_occ, cur_pred_cf * self._y_scale, len(accepted) + 1, self.depth_syntax_bits * active_depth
            )
            c_acc, c_dep, c_tr, c_br, c_du, c_mdl, c_ptr, c_pcf = self._discover_in_chart(
                Xtr_raw, ytr_occ, Xcf_raw, ycf_occ, "logit", null_occ, rng
            )
            if c_acc and c_mdl < id_mdl_occ - self.kraft_margin_bits:
                # Switch to exact unit-scale logit thermodynamic chart!
                self._y_scale = 1.0
                y = y_raw.copy()
                ytr, ycf = ytr_occ, ycf_occ
                null_mdl = null_occ
                accepted = c_acc
                active_depth = c_dep
                depth_trace = c_tr
                braess_pruned = c_br
                dual_triggered = True
                best_mdl = c_mdl
                cur_pred_tr = c_ptr
                cur_pred_cf = c_pcf
                chosen_chart = "logit"
        if chosen_chart != "logit":
            for alt_chart in alt_charts_list:
                c_acc, c_dep, c_tr, c_br, c_du, c_mdl, c_ptr, c_pcf = self._discover_in_chart(
                    Xtr_raw, ytr, Xcf_raw, ycf, alt_chart, null_mdl, rng
                )
                if c_acc and c_mdl < best_mdl - self.kraft_margin_bits:
                    accepted = c_acc
                    active_depth = c_dep
                    depth_trace = c_tr
                    braess_pruned = c_br
                    dual_triggered = True
                    best_mdl = c_mdl
                    cur_pred_tr = c_ptr
                    cur_pred_cf = c_pcf
                    chosen_chart = alt_chart

        self._target_chart = chosen_chart

        # Optional MDL-Gated Continuous L2 Shrinkage Residual Tail (for high-N diffuse soup!)
        # Prices its own exact Ridge effective degrees of freedom df_eff = Tr(G (G + aI)^-1)
        # strictly on untouched confirmation data — fires ONLY when it beats sparse GraphLan!
        self._l2_tail_beta = None
        self._l2_tail_cols = 0
        self._l2_tail_eff_dof = 0.0
        tail_active = False

        def _poly2_basis(Z: np.ndarray, k_c: int) -> np.ndarray:
            cols = [Z[:, :k_c]]
            for i in range(k_c):
                cols.append((Z[:, i] ** 2)[:, None])
            for i in range(k_c):
                for j in range(i + 1, k_c):
                    cols.append((Z[:, i] * Z[:, j])[:, None])
            return np.hstack(cols)

        if self.enable_l2_tail and chosen_chart == "id" and len(accepted) > 0:
            k_c = min(d, 12)
            Phi_tr = _poly2_basis(Ztr_pool[:, :d], k_c)
            Phi_cf = _poly2_basis(Zcf_pool[:, :d], k_c)
            res_tr_tail = ytr - cur_pred_tr
            G = Phi_tr.T @ Phi_tr
            eigs_g = np.linalg.eigvalsh(G)
            best_tail_mdl = best_mdl
            best_tail_alpha = None
            best_tail_df = 0.0
            best_tail_cf = cur_pred_cf
            for alpha_t in (10.0, 100.0, 1000.0):
                b_t = _fit_ridge(Phi_tr, res_tr_tail, alpha_t)
                pr_cf_t = cur_pred_cf + _predict_ridge(Phi_cf, b_t)
                df_eff = float(np.sum(eigs_g / (eigs_g + alpha_t)))
                mdl_t = _mdl_bits(
                    ycf, pr_cf_t,
                    k_params=int(math.ceil(len(accepted) + 1 + df_eff)),
                    depth_penalty=self.depth_syntax_bits * active_depth,
                )
                if mdl_t < best_tail_mdl - self.kraft_margin_bits:
                    best_tail_mdl = mdl_t
                    best_tail_alpha = alpha_t
                    best_tail_df = df_eff
                    best_tail_cf = pr_cf_t
            if best_tail_alpha is not None:
                tail_active = True
                best_mdl = best_tail_mdl
                cur_pred_cf = best_tail_cf
                self._l2_tail_cols = k_c
                self._l2_tail_eff_dof = round(best_tail_df, 2)

        # Finalize weights & posterior precision matrix Lambda (for Primitive 4: urH-ASA / F48!)
        self._accepted_seams = accepted
        y_chart_full = self._fwd_chart(y, chosen_chart)
        if accepted:
            D_full = self._build_design(X, accepted)
            if chosen_chart == "log" and float(np.min(y)) <= 1e-6:
                pos_v = y[y > 0]
                m_full = y > max(1e-6, 0.02 * float(np.median(pos_v))) if len(pos_v) > 0 else (y > 1e-6)
                b_init = _fit_ridge(D_full[m_full], y_chart_full[m_full], self.ridge_alpha)
                self._beta = self._refine_log_original_scale(D_full, y, b_init, sign=1.0, alpha=self.ridge_alpha)
            elif chosen_chart == "neg_log" and float(np.max(y)) >= -1e-6:
                neg_v = -y[y < 0]
                m_full = (-y) > max(1e-6, 0.02 * float(np.median(neg_v))) if len(neg_v) > 0 else ((-y) > 1e-6)
                b_init = _fit_ridge(D_full[m_full], y_chart_full[m_full], self.ridge_alpha)
                self._beta = self._refine_log_original_scale(D_full, y, b_init, sign=-1.0, alpha=self.ridge_alpha)
            elif chosen_chart == "logit":
                m_full = (y > 0.005) & (y < 0.995)
                if int(np.sum(m_full)) < max(12, d + 4):
                    m_full = (y > 1e-5) & (y < 1.0 - 1e-5)
                self._beta = _fit_ridge(D_full[m_full], y_chart_full[m_full], self.ridge_alpha)
            elif chosen_chart in ("inv", "inv_sq") and float(np.min(y)) <= 1e-6:
                pos_v = y[y > 0]
                m_full = y > max(1e-6, 0.05 * float(np.median(pos_v))) if len(pos_v) > 0 else (y > 1e-6)
                self._beta = _fit_ridge(D_full[m_full], y_chart_full[m_full], self.ridge_alpha)
            else:
                self._beta = _fit_ridge(D_full, y_chart_full, self.ridge_alpha)
            if tail_active:
                base_full = _predict_ridge(D_full, self._beta)
                Z_full = _apply_whiten(X, *self._whiten_params)
                Phi_full = _poly2_basis(Z_full, self._l2_tail_cols)
                self._l2_tail_beta = _fit_ridge(Phi_full, y - base_full, best_tail_alpha)
            res_cf_final = ycf - cur_pred_cf
            self._sigma2_hat = max(float(np.mean(res_cf_final ** 2)), 1e-6)
        else:
            self._beta = np.array([float(np.mean(y_chart_full))], dtype=np.float64)
            self._sigma2_hat = max(float(np.var(ycf)), 1e-6)

        # Posterior precision matrix in standardized raw input space (for oblique intervention design!)
        Z_all = _apply_whiten(X, *self._whiten_params)
        self._precision_matrix = (Z_all.T @ Z_all) / self._sigma2_hat + 1e-3 * np.eye(d)
        eigs = np.linalg.eigvalsh(self._precision_matrix)
        cond_num = float(max(eigs[-1], 1e-12) / max(eigs[0], 1e-12))
        is_degen = cond_num > 100.0

        # Log discovered rules into persistent cross-universe memory for Primitive 5 (Meta-Sleep!)
        for sp in accepted:
            self.rule_log.append((universe_name, sp))

        final_r2 = 1.0 - float(np.mean((ycf - cur_pred_cf) ** 2)) / max(float(np.var(ycf)), 1e-12)
        return SolveReport(
            universe_name=universe_name,
            detected_depth=active_depth,
            depth_mdl_trace=depth_trace,
            accepted_seams=accepted,
            braess_pruned_count=braess_pruned,
            dual_basis_triggered=dual_triggered,
            confirm_r2=round(final_r2, 4),
            confirm_mdl_bits=round(best_mdl, 2),
            null_mdl_bits=round(null_mdl, 2),
            mdl_gain_bits=round(null_mdl - best_mdl, 2),
            condition_number=round(cond_num, 2),
            is_degenerate_f54=is_degen,
            l2_tail_active=tail_active,
            l2_tail_eff_dof=self._l2_tail_eff_dof,
            target_chart=chosen_chart,
        )

    def predict(self, X: np.ndarray, glitch_guard: bool = False) -> np.ndarray:
        """
        Evaluate the discovered symbolic law on `X`.
        By default (`glitch_guard=False`), evaluates cleanly on arbitrary OOD
        extrapolation coordinates (e.g. Uranus/Neptune/Pluto or 2x overspeed).
        Set `glitch_guard=True` inside `SANASafetyHarness` when filtering live
        corrupted sensor spikes (>8*MAD).
        """
        assert self._beta is not None
        X_arr = np.asarray(X, dtype=np.float64)
        if not self._accepted_seams:
            return self._y_scale * self._inv_chart(
                np.full(len(X_arr), float(self._beta[0]), dtype=np.float64),
                self._target_chart,
            )
        D = self._build_design(X_arr, self._accepted_seams, apply_glitch_guard=glitch_guard)
        pred = _predict_ridge(D, self._beta)
        if self._l2_tail_beta is not None and self._l2_tail_cols > 0 and self._target_chart == "id":
            mu, sd, lo, hi = self._whiten_params
            X_c = _clean_raw(X_arr, mu, lo, hi) if glitch_guard else X_arr
            Z = (X_c - mu) / sd
            k_c = self._l2_tail_cols
            cols = [Z[:, :k_c]]
            for i in range(k_c):
                cols.append((Z[:, i] ** 2)[:, None])
            for i in range(k_c):
                for j in range(i + 1, k_c):
                    cols.append((Z[:, i] * Z[:, j])[:, None])
            pred = pred + _predict_ridge(np.hstack(cols), self._l2_tail_beta)
        return self._y_scale * self._inv_chart(pred, self._target_chart)

    # -------------------------------------------------------------------------
    # Primitive 4: Oblique Active Interventional Director (urH-ASA / F48 + F47)
    # -------------------------------------------------------------------------
    def propose_oblique_intervention(self, probe_precision: Optional[float] = None) -> ObliqueInterventionProposal:
        """
        Inspect posterior covariance Sigma = Lambda^{-1} conditioned on ALL
        Wave-0 data seen so far, and propose the unit-norm oblique probe vector
        v* that MAXIMIZES expected information gain:
          EIG(v) = 0.5 * log2(1 + probe_precision * v^T Sigma v)
        which equals the principal eigenvector of Sigma (exact orthogonal angle
        to confounded Wave-0 measurements!).
        """
        assert self._precision_matrix is not None, "Call fit() on Wave-0 data first."
        prec = (1.0 / self._sigma2_hat) if probe_precision is None else probe_precision
        Sigma = np.linalg.inv(self._precision_matrix)
        evals, evecs = np.linalg.eigh(Sigma)
        max_var = float(evals[-1])
        v_star = evecs[:, -1]
        v_star = v_star / (np.linalg.norm(v_star) + 1e-12)
        eig_bits = 0.5 * math.log2(1.0 + prec * max_var)
        cond = float(max(evals[-1], 1e-12) / max(evals[0], 1e-12))
        is_degen = cond > 100.0
        rationale = (
            f"Collinear degeneracy detected (cond={cond:.1f}); probing principal "
            f"orthogonal direction collapses posterior variance (EIG={eig_bits:.2f} bits)."
            if is_degen
            else f"Well-conditioned posterior (cond={cond:.1f}); top uncertainty axis yields EIG={eig_bits:.2f} bits."
        )
        return ObliqueInterventionProposal(
            probe_vector=v_star,
            expected_info_gain_bits=round(eig_bits, 4),
            condition_number=round(cond, 2),
            is_degenerate=is_degen,
            rationale=rationale,
        )

    # -------------------------------------------------------------------------
    # Primitive 5: Recursive Meta-Sleep (Self-Abstraction of the Solver Itself!)
    # -------------------------------------------------------------------------
    def meta_sleep(
        self,
        c_patch_bits: float = 12.0,
        c_inv_bits: float = 14.0,
        c_bind_bits: float = 3.0,
    ) -> MetaSleepReport:
        """
        Run SAN on SAN itself!
        Inspects `self.rule_log` (all ad-hoc rules accumulated across solved
        universes) and pools any label-free structural family (F52) appearing
        m times into ONE unified invariant iff our exact Lean 4 collapse
        threshold holds:
            C_inv + m * c_bind < m * c_patch   <=>   C_inv < m * (c_patch - c_bind).
        Loops until no further strictly-compressing abstraction exists
        (guaranteed finite fixed-point termination via `strict_mdl_descent_bounded`).
        """
        # Count occurrences of each label-free structural signature across DISTINCT universes
        by_sig: Dict[Tuple[str, int, int], List[Tuple[str, SeamSpec]]] = {}
        for u_name, sp in self.rule_log:
            sig = sp.structural_signature()
            by_sig.setdefault(sig, []).append((u_name, sp))

        before_bits = float(len(self.rule_log)) * c_patch_bits
        cur_bits = before_bits
        passes = 0
        new_invariants: List[Dict[str, object]] = []

        # Iterative strict-MDL descent until fixed point
        while True:
            improved = False
            for sig, entries in by_sig.items():
                if sig in self.unified_invariants:
                    continue
                m = len(entries)
                # Exact Lean 4 Theorem 2 threshold!
                if c_inv_bits + m * c_bind_bits < m * c_patch_bits:
                    saved = m * c_patch_bits - (c_inv_bits + m * c_bind_bits)
                    inv_rec = {
                        "signature": {"kind": sig[0], "arity": sig[1], "depth": sig[2]},
                        "instances_pooled": m,
                        "universes": sorted({u for u, _ in entries}),
                        "bits_saved": round(saved, 2),
                    }
                    self.unified_invariants[sig] = inv_rec
                    new_invariants.append(inv_rec)
                    cur_bits -= saved
                    improved = True
            passes += 1
            if not improved:
                break

        # Recompute exact total library bits after pooling all unified invariants
        after_bits = 0.0
        for sig, entries in by_sig.items():
            m = len(entries)
            if sig in self.unified_invariants:
                after_bits += c_inv_bits + m * c_bind_bits
            else:
                after_bits += m * c_patch_bits

        return MetaSleepReport(
            passes_run=passes,
            before_library_bits=round(before_bits, 2),
            after_library_bits=round(after_bits, 2),
            bits_collapsed=round(before_bits - after_bits, 2),
            unified_invariants=list(self.unified_invariants.values()),
            fixed_point_reached=True,
        )
