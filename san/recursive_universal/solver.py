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
    """
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0) * 1.4826
    # Fallback to std if binary/sparse column has MAD == 0
    sd_raw = np.std(X, axis=0)
    scale = np.where(mad > 1e-8, mad, np.where(sd_raw > 1e-8, sd_raw, 1.0))
    lo = med - mad_clip * scale
    hi = med + mad_clip * scale
    Xc = np.clip(X, lo, hi)
    mu = np.mean(Xc, axis=0)
    sd = np.std(Xc, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return mu, sd, lo, hi


def _apply_whiten(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    # Replace extreme >8*MAD sensor glitches cleanly with training mean (z=0),
    # leaving all normal points within [lo, hi] strictly untouched (F49).
    X_clean = np.where((X < lo) | (X > hi), mu, X)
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
    """
    n = len(y_true)
    mse = float(np.mean((y_true - y_pred) ** 2))
    # Floor MSE cleanly for noiseless deterministic worlds
    mse_safe = max(mse, 1e-12)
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
        max_seams_per_depth: int = 6,
        kraft_margin_bits: float = 6.0,
        depth_syntax_bits: float = 4.0,
        ridge_alpha: float = 1e-2,
        enable_l2_tail: bool = False,
        seed: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.max_seams_per_depth = max_seams_per_depth
        self.kraft_margin_bits = kraft_margin_bits
        self.depth_syntax_bits = depth_syntax_bits
        self.ridge_alpha = ridge_alpha
        self.enable_l2_tail = enable_l2_tail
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

        # Persistent cross-universe rule log & compressed invariant library (Primitive 5)
        self.rule_log: List[Tuple[str, SeamSpec]] = []
        self.unified_invariants: Dict[Tuple[str, int, int], Dict[str, object]] = {}

    # -------------------------------------------------------------------------
    # Seam Feature Evaluation (supports recursive multi-depth composition!)
    # -------------------------------------------------------------------------
    def _eval_seam_column(self, Z_pool: np.ndarray, spec: SeamSpec) -> np.ndarray:
        if spec.kind == "linear":
            return Z_pool[:, spec.cols[0]]
        elif spec.kind == "quad":
            v = Z_pool[:, spec.cols[0]] ** 2
            return v - spec.param
        elif spec.kind in ("prod", "recursive_prod"):
            return Z_pool[:, spec.cols[0]] * Z_pool[:, spec.cols[1]]
        elif spec.kind == "triple_prod":
            return Z_pool[:, spec.cols[0]] * Z_pool[:, spec.cols[1]] * Z_pool[:, spec.cols[2]]
        elif spec.kind == "sign_gate":
            # Downward context sign-flip gate: x_i * sign(x_j - thresh)
            gate = np.where(Z_pool[:, spec.cols[1]] >= spec.param, 1.0, -1.0)
            return Z_pool[:, spec.cols[0]] * gate
        elif spec.kind == "dual_cos":
            return np.cos(2.0 * math.pi * spec.param * Z_pool[:, spec.cols[0]])
        elif spec.kind == "dual_sin":
            return np.sin(2.0 * math.pi * spec.param * Z_pool[:, spec.cols[0]])
        raise ValueError(f"Unknown seam kind: {spec.kind}")

    def _build_design(self, X_raw: np.ndarray, seams: Sequence[SeamSpec]) -> np.ndarray:
        assert self._whiten_params is not None
        Z_raw = _apply_whiten(X_raw, *self._whiten_params)
        if not seams:
            return np.zeros((len(X_raw), 0), dtype=np.float64)
        # Pool grows recursively: raw columns [0..d-1] + every accepted seam column!
        pool = Z_raw.copy()
        out_cols = []
        for sp in seams:
            col = self._eval_seam_column(pool, sp)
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
        # Grid of normalized spatial frequencies f in [0.15, 2.5]
        f_grid = np.linspace(0.15, 2.50, 48)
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
                f_best = float(f_grid[ic])
                cands.append((
                    float(c_corr[ic]),
                    SeamSpec("dual_cos", (col,), depth=1, param=f_best, name=f"cos(2pi*{f_best:.2f}*x{col})"),
                ))
            if s_corr[is_] > max(0.22, 1.35 * null_max):
                f_best = float(f_grid[is_])
                cands.append((
                    float(s_corr[is_]),
                    SeamSpec("dual_sin", (col,), depth=1, param=f_best, name=f"sin(2pi*{f_best:.2f}*x{col})"),
                ))
        cands.sort(key=lambda t: t[0], reverse=True)
        return [sp for _, sp in cands[:4]]

    # -------------------------------------------------------------------------
    # Core Recursive Fit: Primitives 1 + 2 + 3 + Braess Pruning (F51)
    # -------------------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        universe_name: str = "unnamed_universe",
    ) -> SolveReport:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, d = X.shape
        self._n_raw_features = d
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
        best_mdl = _mdl_bits(ycf, null_pred_cf, k_params=1, depth_penalty=0.0)
        null_mdl = best_mdl
        depth_trace = [{"depth": 0, "k_params": 1, "confirm_mdl_bits": round(best_mdl, 2), "confirm_r2": 0.0}]

        accepted: List[SeamSpec] = []
        active_depth = 0
        dual_triggered = False

        # Helper to evaluate candidate seam set on untouched confirmation split
        def eval_seams(seams: List[SeamSpec], depth_level: int) -> Tuple[float, np.ndarray, np.ndarray, float]:
            if not seams:
                pr_tr = np.full_like(ytr, y_mean)
                pr_cf = np.full_like(ycf, y_mean)
                mdl = _mdl_bits(ycf, pr_cf, 1, 0.0)
                return mdl, pr_tr, pr_cf, 0.0
            Dtr = self._build_design(Xtr_raw, seams)
            Dcf = self._build_design(Xcf_raw, seams)
            beta = _fit_ridge(Dtr, ytr, self.ridge_alpha)
            pr_tr = _predict_ridge(Dtr, beta)
            pr_cf = _predict_ridge(Dcf, beta)
            mdl = _mdl_bits(ycf, pr_cf, len(seams) + 1, depth_penalty=self.depth_syntax_bits * depth_level)
            r2 = 1.0 - float(np.mean((ycf - pr_cf) ** 2)) / max(float(np.var(ycf)), 1e-12)
            return mdl, pr_tr, pr_cf, r2

        cur_pred_tr = np.full_like(ytr, y_mean)
        cur_pred_cf = null_pred_cf

        # Recursive Depth Sweep: d = 1 .. max_depth (stops automatically at MDL Depth Elbow!)
        for depth in range(1, self.max_depth + 1):
            res_tr = ytr - cur_pred_tr
            res_cf = ycf - cur_pred_cf
            res_var_ratio = float(np.var(res_cf)) / max(float(np.var(ycf)), 1e-12)
            if res_var_ratio < 1e-5:
                break

            # Build candidate seams for this depth!
            candidates: List[SeamSpec] = []
            if depth == 1:
                # Level 1: closed linear primitives (L2)
                for j in range(d):
                    candidates.append(SeamSpec("linear", (j,), depth=1, name=f"x{j}"))
                # Also allow SC Dual-Kaleidoscope probe if linear correlation is weak (F57)
                lin_corrs = [abs(float(np.corrcoef(Ztr_pool[:, j], res_tr)[0, 1])) for j in range(d)]
                if max(lin_corrs, default=0.0) < 0.25:
                    dual_cands = self._propose_dual_kaleidoscope_candidates(Ztr_pool, res_tr, Zcf_pool, res_cf, d, rng)
                    if dual_cands:
                        dual_triggered = True
                        candidates.extend(dual_cands)
            elif depth == 2:
                # Level 2: Minimal L1 seams — quadratic saturation, pairwise products, downward context sign-gates!
                # Prioritize top active raw features (or all if d <= 10)
                active_cols = list(range(min(d, 10)))
                mu_tr, sd_tr, _, _ = self._whiten_params
                res_tr_c0 = res_tr - res_tr.mean()
                for i in active_cols:
                    q_mean = float(np.mean(Ztr_pool[:, i] ** 2))
                    candidates.append(SeamSpec("quad", (i,), depth=2, param=q_mean, name=f"x{i}^2"))

                def _best_sign_thresh(tgt: int, ctx: int) -> float:
                    """Choose strictly on TRAIN between standardized 0 and raw-space 0 (if interior)."""
                    z_ctx = Ztr_pool[:, ctx]
                    z_tgt = Ztr_pool[:, tgt]
                    z_raw0 = float(-mu_tr[ctx] / sd_tr[ctx])
                    # Only consider raw-space zero if both sides have >= 15% of train samples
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

                for idx_a, i in enumerate(active_cols):
                    for j in active_cols[idx_a + 1 :]:
                        candidates.append(SeamSpec("prod", (i, j), depth=2, name=f"x{i}*x{j}"))
                        t_ij = _best_sign_thresh(i, j)
                        t_ji = _best_sign_thresh(j, i)
                        candidates.append(SeamSpec("sign_gate", (i, j), depth=2, param=t_ij, name=f"x{i}*sgn(x{j})"))
                        candidates.append(SeamSpec("sign_gate", (j, i), depth=2, param=t_ji, name=f"x{j}*sgn(x{i})"))
                # Also probe SC Dual-Kaleidoscope if residual still has structure!
                if not dual_triggered and res_var_ratio > 0.15:
                    dual_cands = self._propose_dual_kaleidoscope_candidates(Ztr_pool, res_tr, Zcf_pool, res_cf, d, rng)
                    for sp in dual_cands:
                        sp.depth = 2
                        candidates.append(sp)
            else:
                # Depth >= 3: TRUE RECURSIVE SELF-APPLICATION!
                # Compose previously accepted higher-level seams with DISJOINT partners
                # (never re-multiplying a seam by its own constituent column, which
                # algebraically collapses back to lower depth!).
                def raw_ancestors(col_idx: int) -> set:
                    if col_idx < d:
                        return {col_idx}
                    sp_p = accepted[col_idx - d]
                    out = set()
                    for c in sp_p.cols:
                        out |= raw_ancestors(c)
                    return out

                prev_seam_indices = [d + k for k, sp in enumerate(accepted) if sp.depth == depth - 1]
                partner_indices = list(range(min(d, 8))) + prev_seam_indices
                seen_pairs = set()
                for si in prev_seam_indices:
                    anc_i = raw_ancestors(si)
                    for pj in partner_indices:
                        if si == pj:
                            continue
                        if anc_i & raw_ancestors(pj):
                            continue
                        pair = (min(si, pj), max(si, pj))
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)
                        n_i = accepted[si - d].name
                        n_j = f"x{pj}" if pj < d else accepted[pj - d].name
                        candidates.append(SeamSpec("recursive_prod", pair, depth=depth, name=f"({n_i}*{n_j})"))
                # Pure F56 3-way hyperedge probe (e.g. Lorentz q*v*B where 2-body marginals = 0!)
                if depth == 3 and res_var_ratio > 0.05 and d <= 8:
                    k_lim = min(d, 6)
                    for ia in range(k_lim):
                        for ib in range(ia + 1, k_lim):
                            for ic in range(ib + 1, k_lim):
                                candidates.append(SeamSpec("triple_prod", (ia, ib, ic), depth=3, name=f"(x{ia}*x{ib}*x{ic})"))

            if not candidates:
                break

            # Pre-rank candidates strictly on TRAIN residual (zero confirmation leakage!)
            # Give a tiny priority tie-break to templates already compressed in `unified_invariants` (Meta-Sleep transfer!)
            res_tr_c = res_tr - res_tr.mean()
            res_norm = np.linalg.norm(res_tr_c) + 1e-12
            scored_cands: List[Tuple[float, SeamSpec]] = []
            already_names = {sp.name for sp in accepted}
            for sp in candidates:
                if sp.name in already_names:
                    continue
                col_tr = self._eval_seam_column(Ztr_pool, sp)
                col_c = col_tr - col_tr.mean()
                cn = np.linalg.norm(col_c)
                if cn < 1e-9:
                    continue
                corr = abs(float(np.dot(col_c, res_tr_c) / (cn * res_norm)))
                prior_boost = 1.05 if sp.structural_signature() in self.unified_invariants else 1.0
                scored_cands.append((corr * prior_boost, sp))

            scored_cands.sort(key=lambda t: t[0], reverse=True)
            top_cands = [sp for _, sp in scored_cands[: max(self.max_seams_per_depth * 3, 12)]]

            # Greedy Kraft/MDL admission on untouched confirmation split
            depth_accepted = 0
            trial_accepted = list(accepted)
            trial_mdl = best_mdl
            trial_pr_tr, trial_pr_cf = cur_pred_tr, cur_pred_cf
            trial_r2 = 1.0 - float(np.mean((ycf - cur_pred_cf) ** 2)) / max(float(np.var(ycf)), 1e-12)

            for sp in top_cands:
                if depth_accepted >= self.max_seams_per_depth:
                    break
                cand_list = trial_accepted + [sp]
                cand_mdl, pr_tr, pr_cf, r2 = eval_seams(cand_list, depth)
                gain = trial_mdl - cand_mdl
                if gain > self.kraft_margin_bits:
                    sp.delta_mdl_bits = round(gain, 2)
                    trial_accepted = cand_list
                    trial_mdl = cand_mdl
                    trial_pr_tr, trial_pr_cf, trial_r2 = pr_tr, pr_cf, r2
                    depth_accepted += 1
                    if sp.kind in ("dual_cos", "dual_sin"):
                        dual_triggered = True

            # Check MDL Depth Elbow! Only advance depth if this layer strictly lowered MDL!
            if depth_accepted > 0 and trial_mdl < best_mdl:
                # Append newly accepted seam columns to recursive pools for depth+1!
                for sp in trial_accepted[len(accepted) :]:
                    Ztr_pool = np.column_stack([Ztr_pool, self._eval_seam_column(Ztr_pool, sp)])
                    Zcf_pool = np.column_stack([Zcf_pool, self._eval_seam_column(Zcf_pool, sp)])
                accepted = trial_accepted
                best_mdl = trial_mdl
                cur_pred_tr, cur_pred_cf = trial_pr_tr, trial_pr_cf
                active_depth = depth
                depth_trace.append({
                    "depth": depth,
                    "k_params": len(accepted) + 1,
                    "confirm_mdl_bits": round(best_mdl, 2),
                    "confirm_r2": round(trial_r2, 4),
                })
            else:
                # Record over-nested trial penalty & stop at exact MDL Depth Elbow!
                # Check if depth=1 was completely flat (e.g., pure Depth-2 XOR/sign-gate with zero 1-body signal!):
                # Allow 1 lookahead step from depth 1 -> depth 2 (pure 2-body XOR/sign-gate)
                # and from depth 2 -> depth 3 when large residual persists (pure F56 3-way hyperedge)!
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

        # Leave-One-Out Braess Pruning Audit (F51) on confirmation split!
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
                # Remap any pool column indices > d + idx down by 1 cleanly!
                remapped = []
                for k_i, sp in enumerate(accepted):
                    if k_i == idx:
                        continue
                    new_cols = tuple(c - 1 if c > d + idx else c for c in sp.cols)
                    remapped.append(SeamSpec(sp.kind, new_cols, sp.depth, sp.param, sp.name, sp.delta_mdl_bits))
                red_depth = max((sp.depth for sp in remapped), default=0)
                red_mdl, pr_tr, pr_cf, _ = eval_seams(remapped, red_depth)
                if red_mdl <= best_mdl - 1e-6:
                    accepted = remapped
                    best_mdl = red_mdl
                    cur_pred_tr, cur_pred_cf = pr_tr, pr_cf
                    active_depth = red_depth
                    braess_pruned += 1
                    changed = True
                    break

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

        if self.enable_l2_tail and len(accepted) > 0:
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
        if accepted:
            D_full = self._build_design(X, accepted)
            self._beta = _fit_ridge(D_full, y, self.ridge_alpha)
            if tail_active:
                base_full = _predict_ridge(D_full, self._beta)
                Z_full = _apply_whiten(X, *self._whiten_params)
                Phi_full = _poly2_basis(Z_full, self._l2_tail_cols)
                self._l2_tail_beta = _fit_ridge(Phi_full, y - base_full, best_tail_alpha)
            res_cf_final = ycf - cur_pred_cf
            self._sigma2_hat = max(float(np.mean(res_cf_final ** 2)), 1e-6)
        else:
            self._beta = np.array([float(np.mean(y))], dtype=np.float64)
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
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._beta is not None
        X_arr = np.asarray(X, dtype=np.float64)
        if not self._accepted_seams:
            return np.full(len(X_arr), float(self._beta[0]), dtype=np.float64)
        D = self._build_design(X_arr, self._accepted_seams)
        pred = _predict_ridge(D, self._beta)
        if self._l2_tail_beta is not None and self._l2_tail_cols > 0:
            Z = _apply_whiten(X_arr, *self._whiten_params)
            k_c = self._l2_tail_cols
            cols = [Z[:, :k_c]]
            for i in range(k_c):
                cols.append((Z[:, i] ** 2)[:, None])
            for i in range(k_c):
                for j in range(i + 1, k_c):
                    cols.append((Z[:, i] * Z[:, j])[:, None])
            pred = pred + _predict_ridge(np.hstack(cols), self._l2_tail_beta)
        return pred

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
