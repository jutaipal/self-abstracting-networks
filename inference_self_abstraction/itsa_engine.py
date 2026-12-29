"""Core domain-agnostic Inference-Time Self-Abstraction (ITSA) engine.

Implements the 3-timescale framework formalized in
`proofs/InferenceSelfAbstraction.lean` and `THEORY.md`:

  Timescale 1 (Per-instance, fast path + ephemeral workspace):
    - Execute compact anchored base model G on Z = phi(x).
    - Evaluate cheap signed collision triggers:
        (a) Signed Autoseed-Anomaly (multiplicative parallel-slope + local curvature /
            co-activation deficit on X),
        (b) Multi-hypothesis / concrete-invariant contradiction,
        (c) Dormant context-conditioned ick ledger hit.
    - When triggered without sufficient collective support, resolve inside an
      ephemeral workspace (zero permanent mutation of G) and emit calibrated
      predictive + structural uncertainty.

  Timescale 2 (Within-episode / stream, collective prequential MDL ledger):
    - Log conditional residuals and conditioning contexts into an ick ledger
      (following `RECURSIVE_ICK.md`).
    - Propose reversible anchor-preserving local splits `beta*(g - c) + (beta + delta)*c`
      and sparse non-additive interaction candidates (AND, signed XOR, regime offsets).
    - Promote a context-local revision ONLY when collective prequential NLL gain
      exceeds `edit_bits + sel_bits` AND passes a finite-sample t/permutation guard
      (strictly respecting the zero-discovery mandate under pure noise).

  Timescale 3 (Cross-episode soft library consolidation):
    - Amortize repeated episode discoveries into a soft, revisable library L with
      explicit 1-bit escape hatch (`soft_escape_hatch_inference_dominance`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Multi-metric evaluator (AGENTS.md F45: never judge by a single scalar)
# ---------------------------------------------------------------------------
def gaussian_nll_bits(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Strictly proper Gaussian negative log-likelihood in bits/sample."""
    s = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-4)
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    nll_nats = 0.5 * np.log(2.0 * math.pi * s * s) + 0.5 * ((y - mu) / s) ** 2
    return float(np.mean(nll_nats) / math.log(2.0))


def compute_multi_metric_vector(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    rare_mask: Optional[np.ndarray] = None,
    cat_threshold: float = 1.5,
    base_mu: Optional[np.ndarray] = None,
    uncollided_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute the full F45 multi-metric evaluation vector."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-4)
    err = np.abs(y - mu)
    mse = float(np.mean((y - mu) ** 2))
    rmse = math.sqrt(mse)
    var_y = float(np.var(y))
    r2 = float(1.0 - mse / max(var_y, 1e-12))
    nll_b = gaussian_nll_bits(y, mu, sigma)

    # 90% central prediction interval coverage (z_0.95 = 1.64485)
    z = (y - mu) / sigma
    cov90 = float(np.mean(np.abs(z) <= 1.6448536269514722))
    # PIT calibration error (uniformity of normal CDF of standardized residuals)
    from scipy.special import erf
    pit = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    hist, _ = np.histogram(pit, bins=10, range=(0.0, 1.0), density=True)
    pit_ece = float(np.mean(np.abs(hist - 1.0)) * 0.1)

    cat_mask = err > cat_threshold
    cat_rate = float(np.mean(cat_mask))
    cat_sev = float(np.mean(err[cat_mask])) if np.any(cat_mask) else 0.0
    q99 = float(np.quantile(err, 0.99))

    out = {
        "rmse": rmse,
        "r2": r2,
        "nll_bits": nll_b,
        "cov90": cov90,
        "pit_ece": pit_ece,
        "cat_rate": cat_rate,
        "cat_severity": cat_sev,
        "q99_err": q99,
    }

    if rare_mask is not None and np.any(rare_mask):
        rm = np.asarray(rare_mask, dtype=bool)
        r_err = err[rm]
        out["rare_rmse"] = float(math.sqrt(np.mean((y[rm] - mu[rm]) ** 2)))
        out["rare_cat_rate"] = float(np.mean(r_err > cat_threshold))
        out["rare_q99_err"] = float(np.quantile(r_err, 0.99))
        out["rare_nll_bits"] = gaussian_nll_bits(y[rm], mu[rm], sigma[rm])

    if base_mu is not None and uncollided_mask is not None and np.any(uncollided_mask):
        um = np.asarray(uncollided_mask, dtype=bool)
        out["anchor_drift_rmse"] = float(
            math.sqrt(np.mean((mu[um] - np.asarray(base_mu)[um]) ** 2))
        )
    else:
        out["anchor_drift_rmse"] = 0.0

    return out


# ---------------------------------------------------------------------------
# Signed Autoseed-Anomaly Input Collision Detector (multiplicative parallel-slope)
# ---------------------------------------------------------------------------
class SignedAutoseedAnomalyDetector:
    """Detect positive bursts, negative absent craters, and interior negative shoulders
    on discrete/binarized feature vectors using 2-edit multiplicative parallel-slope
    squares (Theorems 18–20 in `InferenceSelfAbstraction.lean`).
    """

    def __init__(self, pseudocount: float = 0.5, z_thresh: float = 3.0):
        self.pseudocount = pseudocount
        self.z_thresh = z_thresh
        self.n_train: int = 0
        self.d: int = 0
        self.p1: Optional[np.ndarray] = None
        self.pair_counts: Optional[np.ndarray] = None  # (d, d, 2, 2)
        self.pair_log_or: Optional[np.ndarray] = None  # (d, d) signed log odds-ratio
        self.pair_z: Optional[np.ndarray] = None

    def fit(self, X_bin: np.ndarray) -> "SignedAutoseedAnomalyDetector":
        B = (np.asarray(X_bin) > 0.5).astype(np.int64)
        self.n_train, self.d = B.shape
        self.p1 = (B.sum(axis=0) + self.pseudocount) / (self.n_train + 2.0 * self.pseudocount)
        pc = np.zeros((self.d, self.d, 2, 2), dtype=np.float64)
        log_or = np.zeros((self.d, self.d), dtype=np.float64)
        z_mat = np.zeros((self.d, self.d), dtype=np.float64)
        for i in range(self.d):
            bi = B[:, i]
            for j in range(i + 1, self.d):
                bj = B[:, j]
                n00 = float(np.sum((bi == 0) & (bj == 0))) + self.pseudocount
                n10 = float(np.sum((bi == 1) & (bj == 0))) + self.pseudocount
                n01 = float(np.sum((bi == 0) & (bj == 1))) + self.pseudocount
                n11 = float(np.sum((bi == 1) & (bj == 1))) + self.pseudocount
                pc[i, j] = [[n00, n01], [n10, n11]]
                pc[j, i] = [[n00, n10], [n01, n11]]
                # Multiplicative parallel-slope log-contrast: log((n00 * n11) / (n10 * n01))
                lor = math.log((n00 * n11) / (n10 * n01))
                se = math.sqrt(1.0 / n00 + 1.0 / n10 + 1.0 / n01 + 1.0 / n11)
                log_or[i, j] = log_or[j, i] = lor
                z_mat[i, j] = z_mat[j, i] = lor / max(se, 1e-6)
        self.pair_counts = pc
        self.pair_log_or = log_or
        self.pair_z = z_mat
        return self

    def score_input(self, x_bin: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """Score a single test input for signed Autoseed collision.

        Returns `(signed_anomaly_score, details)` where a large positive score flags
        an unexpected/forbidden co-occurrence (negative shoulder or absent crater
        relative to the multiplicative skirt `n10 * n01 / n00`).
        """
        assert self.pair_counts is not None and self.p1 is not None
        b = (np.asarray(x_bin) > 0.5).astype(np.int64)
        max_neg_score = 0.0
        max_pos_score = 0.0
        worst_pair = (-1, -1)
        for i in range(self.d):
            for j in range(i + 1, self.d):
                n00, n01 = self.pair_counts[i, j, 0, 0], self.pair_counts[i, j, 0, 1]
                n10, n11 = self.pair_counts[i, j, 1, 0], self.pair_counts[i, j, 1, 1]
                obs_cell = self.pair_counts[i, j, b[i], b[j]]
                tot = n00 + n01 + n10 + n11
                row = (n10 + n11) if b[i] == 1 else (n00 + n01)
                col = (n01 + n11) if b[j] == 1 else (n00 + n10)
                exp_cell = max(row * col / tot, 1e-6)
                z_cell = (obs_cell - exp_cell) / math.sqrt(exp_cell + 1.0)
                # Log-fold depletion relative to multiplicative parallel-slope skirt
                # (immune to mild partition recoil on abundant cells!)
                log_ratio = math.log(obs_cell / exp_cell)
                # Signed support-gated anomaly score (bits of depletion/enrichment)
                if z_cell < -2.0 and log_ratio < 0.0:
                    sc = -log_ratio / math.log(2.0)
                    if sc > max_neg_score:
                        max_neg_score = sc
                        worst_pair = (i, j)
                elif z_cell > 2.0 and log_ratio > 0.0:
                    sc = log_ratio / math.log(2.0)
                    if sc > max_pos_score:
                        max_pos_score = sc
        return max_neg_score, {
            "neg_shoulder_bits": max_neg_score,
            "pos_peak_bits": max_pos_score,
            "worst_i": float(worst_pair[0]),
            "worst_j": float(worst_pair[1]),
        }


# ---------------------------------------------------------------------------
# Candidate local structural edit (anchor-preserving split / sparse interaction)
# ---------------------------------------------------------------------------
@dataclass
class StructuralEdit:
    """Reversible local structural edit promoted during inference."""
    name: str
    kind: str  # "anchor_split" | "gated_xor" | "pair_and" | "regime_offset"
    indices: Tuple[int, ...]
    weight: float
    edit_bits: float
    support_n: int
    mdl_gain_bits: float
    t_stat: float
    active: bool = True

    def eval_basis(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the localized basis feature `c(X)` (zero on uncollided inputs!)."""
        X2 = np.atleast_2d(X)
        if self.kind == "anchor_split":
            # Anchor g = X[:, i0] restricted to sub-context (X[:, i1] > 0) & (X[:, i2] > 0)
            i0, i1, i2 = self.indices
            mask = (X2[:, i1] > 0.5) & (X2[:, i2] > 0.5)
            out = X2[:, i0] * mask.astype(np.float64)
        elif self.kind == "anchor_split_1":
            i0, i1 = self.indices
            mask = X2[:, i1] > 0.5
            out = X2[:, i0] * mask.astype(np.float64)
        elif self.kind == "gated_xor":
            g, a, b = self.indices
            gate = (X2[:, g] > 0.5).astype(np.float64)
            xa = (X2[:, a] > 0.5).astype(np.int64)
            xb = (X2[:, b] > 0.5).astype(np.int64)
            xor_signed = np.where((xa ^ xb) == 1, 1.0, -1.0)
            out = gate * xor_signed
        elif self.kind == "pair_and":
            a, b = self.indices
            out = ((X2[:, a] > 0.5) & (X2[:, b] > 0.5)).astype(np.float64)
        elif self.kind == "regime_offset":
            out = np.ones(X2.shape[0], dtype=np.float64)
        else:
            raise ValueError(f"Unknown edit kind: {self.kind}")
        return out if X.ndim == 2 else out[0]


@dataclass
class IckLedgerEntry:
    """Context-conditioned inference collision record (per `RECURSIVE_ICK.md`)."""
    t: int
    x: np.ndarray
    residual: float
    collision_z: float
    conditioning_version: int


class InferenceTimeSelfAbstractor:
    """3-Timescale Inference-Time Self-Abstraction (ITSA) engine.

    Supports both:
      - `guarded=True` (`ITSA_Full`): enforces collective prequential MDL +
        adaptive selection-bit guard + Bonferroni/t-stat noise floor + anchor
        preservation (Theorems 8, 9, 12, 14, 15).
      - `guarded=False` (`Greedy_N1_ITSA` ablation): mutates eagerly on small
        noisy collisions without the collective MDL/selection-bit guard.
    """

    def __init__(
        self,
        base_predict_fn: Callable[[np.ndarray], np.ndarray],
        base_sigma: float,
        n_features: int,
        *,
        anchor_indices: Sequence[int] = (0, 1, 2, 3),
        guarded: bool = True,
        bidirectional: bool = True,
        sel_bits: float = 10.0,
        min_support: int = 8,
        max_edits: int = 6,
        check_interval: int = 12,
        enable_gated_xor: bool = True,
        enable_anchor_splits: bool = True,
        enable_regime_offset: bool = False,
        soft_library: Optional[List[StructuralEdit]] = None,
    ):
        self.base_predict_fn = base_predict_fn
        self.base_sigma = float(max(base_sigma, 1e-3))
        self.n_features = n_features
        self.anchor_indices = tuple(anchor_indices)
        self.guarded = guarded
        self.bidirectional = bidirectional
        self.sel_bits = float(sel_bits)
        self.min_support = int(min_support)
        self.max_edits = int(max_edits)
        self.check_interval = int(check_interval)
        self.enable_gated_xor = enable_gated_xor
        self.enable_anchor_splits = enable_anchor_splits
        self.enable_regime_offset = enable_regime_offset
        self.soft_library: List[StructuralEdit] = list(soft_library or [])

        # Episode state
        self.promoted_edits: List[StructuralEdit] = []
        self.ick_ledger: List[IckLedgerEntry] = []
        self.seen_X: List[np.ndarray] = []
        self.seen_y: List[float] = []
        self.seen_base: List[float] = []
        self.version: int = 0
        self.n_ephemeral_triggers: int = 0
        self.n_promotions: int = 0
        self.n_reversions: int = 0
        self._candidate_pool: List[Tuple[str, str, Tuple[int, ...], float]] = []
        self._build_candidate_pool()

    def _build_candidate_pool(self) -> None:
        """Build structured candidate vocabulary with explicit MDL code lengths (bits)."""
        pool: List[Tuple[str, str, Tuple[int, ...], float]] = []
        d = self.n_features
        log2_d = math.log2(max(d, 2))
        # Parameter precision cost (~5.5 bits per continuous weight via Laplace/Rissanen)
        param_bits = 5.5

        if self.enable_regime_offset:
            pool.append(("regime_offset", "regime_offset", (), 2.0 + param_bits))

        if self.enable_anchor_splits:
            # 1-condition & 2-condition anchor-preserving local splits
            for g in self.anchor_indices:
                if g >= d:
                    continue
                for i1 in range(d):
                    if i1 == g:
                        continue
                    # 1-variable split: cost = type + index(g) + index(i1) + param
                    pool.append((
                        f"split_{g}_if_{i1}",
                        "anchor_split_1",
                        (g, i1),
                        3.0 + 2.0 * log2_d + param_bits,
                    ))
                    for i2 in range(i1 + 1, d):
                        if i2 == g:
                            continue
                        pool.append((
                            f"split_{g}_if_{i1}_{i2}",
                            "anchor_split",
                            (g, i1, i2),
                            3.0 + 3.0 * log2_d + param_bits,
                        ))

        if self.enable_gated_xor:
            # Gated non-additive XOR interactions: gate g on (a XOR b)
            for g in range(d):
                for a in range(d):
                    if a == g:
                        continue
                    for b in range(a + 1, d):
                        if b == g:
                            continue
                        pool.append((
                            f"xor_{g}_of_{a}_{b}",
                            "gated_xor",
                            (g, a, b),
                            3.5 + 3.0 * log2_d + param_bits,
                        ))
        self._candidate_pool = pool

    def _active_keys(self) -> set:
        return {(e.kind, e.indices) for e in self.promoted_edits if e.active}

    def predict_one(self, x: np.ndarray) -> Tuple[float, float, bool]:
        """Strictly causal prediction for a single test input `x` BEFORE seeing `y`.

        Returns `(mu_hat, sigma_hat, expanded_flag)`.
        """
        x1 = np.asarray(x, dtype=np.float64)
        mu = float(self.base_predict_fn(x1[None, :])[0])
        expanded = False
        struct_var = 0.0

        # Apply promoted episode-local anchor-preserving edits
        for ed in self.promoted_edits:
            if not ed.active:
                continue
            val = float(ed.eval_basis(x1))
            if val != 0.0:
                mu += ed.weight * val
                expanded = True
                # Parameter uncertainty scales as sigma^2 / support_n
                struct_var += (self.base_sigma ** 2) / max(ed.support_n, 1)

        # Check soft library (Timescale 3) for ephemeral structural uncertainty
        # if a library rule activates on x without yet being promoted in this episode
        for lib_ed in self.soft_library:
            if (lib_ed.kind, lib_ed.indices) in self._active_keys():
                continue
            val = float(lib_ed.eval_basis(x1))
            if val != 0.0:
                # Ephemeral workspace flags competing hypothesis uncertainty (Theorem 17)
                expanded = True
                struct_var += 0.25 * (lib_ed.weight * val) ** 2

        sigma_hat = math.sqrt(self.base_sigma ** 2 + struct_var)
        return mu, sigma_hat, expanded

    def observe_and_revise(self, t: int, x: np.ndarray, y: float) -> Optional[StructuralEdit]:
        """Observe ground-truth `y_t` AFTER predicting, log any collision to the
        context-conditioned ick ledger, and test for collective prequential MDL
        promotion (Timescale 2).
        """
        x1 = np.asarray(x, dtype=np.float64)
        base_pred = float(self.base_predict_fn(x1[None, :])[0])
        mu_cur, _, _ = self.predict_one(x1)
        resid = float(y) - mu_cur
        z_coll = abs(resid) / self.base_sigma

        self.seen_X.append(x1)
        self.seen_y.append(float(y))
        self.seen_base.append(base_pred)

        # Timescale 1 collision log (ephemeral!)
        if z_coll >= 2.2:
            self.n_ephemeral_triggers += 1
            self.ick_ledger.append(
                IckLedgerEntry(
                    t=t,
                    x=x1,
                    residual=resid,
                    collision_z=z_coll,
                    conditioning_version=self.version,
                )
            )

        active_count = sum(1 for e in self.promoted_edits if e.active)
        if active_count >= self.max_edits:
            return None

        if not self.guarded:
            # Uncalibrated Greedy n=1 ablation: eagerly promote on small support
            if z_coll >= 2.0 and len(self.seen_X) >= 3:
                return self._try_promote_greedy_uncalibrated()
            return None

        # Guarded ITSA_Full: check collective prequential MDL periodically
        if (t + 1) % self.check_interval != 0 or len(self.seen_X) < self.min_support:
            return None
        return self._try_promote_guarded_mdl()

    def _current_residuals(self) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(self.seen_X, dtype=np.float64)
        y_arr = np.asarray(self.seen_y, dtype=np.float64)
        pred = np.asarray(self.seen_base, dtype=np.float64).copy()
        for ed in self.promoted_edits:
            if ed.active:
                pred += ed.weight * ed.eval_basis(X_arr)
        return X_arr, y_arr - pred

    def _joint_refit_promoted(self, X_arr: np.ndarray, y_minus_base: np.ndarray) -> None:
        """Jointly refit all active promoted edits via ridge-stabilized least squares
        so conditioning context stays exact (`RECURSIVE_ICK.md`)."""
        active = [e for e in self.promoted_edits if e.active]
        if not active:
            return
        Phi = np.column_stack([e.eval_basis(X_arr) for e in active])
        reg = 1e-2 * np.eye(len(active))
        w = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y_minus_base)
        for e, wi in zip(active, w):
            e.weight = float(wi)

    def _prune_stale_edits(self, X_arr: np.ndarray, y_minus_base: np.ndarray, sigma_noise: float) -> None:
        """Bidirectional inference-time contraction (BASA `Expand -> Refit -> Contract`):
        Re-evaluates every active edit conditional on all other active edits; prunes
        stale coarse proxies whose conditional MDL gain drops below their bit cost."""
        while True:
            active = [e for e in self.promoted_edits if e.active]
            if len(active) <= 1:
                break
            Phi = np.column_stack([e.eval_basis(X_arr) for e in active])
            reg = 1e-2 * np.eye(len(active))
            w_full = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y_minus_base)
            rss_full = float(np.sum((y_minus_base - Phi @ w_full) ** 2))

            worst_slack = 0.0
            worst_ed: Optional[StructuralEdit] = None
            for j, ed in enumerate(active):
                keep = [k for k in range(len(active)) if k != j]
                Phi_sub = Phi[:, keep]
                reg_sub = 1e-2 * np.eye(len(keep))
                w_sub = np.linalg.solve(Phi_sub.T @ Phi_sub + reg_sub, Phi_sub.T @ y_minus_base)
                rss_sub = float(np.sum((y_minus_base - Phi_sub @ w_sub) ** 2))
                cond_gain_bits = (rss_sub - rss_full) / (2.0 * (sigma_noise ** 2) * math.log(2.0))
                slack = cond_gain_bits - ed.edit_bits
                if slack < worst_slack:
                    worst_slack = slack
                    worst_ed = ed

            if worst_ed is not None:
                worst_ed.active = False
                self.n_reversions += 1
                self.version += 1
                self._joint_refit_promoted(X_arr, y_minus_base)
            else:
                break

    def _eval_candidate_matrix(self, X_arr: np.ndarray) -> np.ndarray:
        """Vectorized evaluation of all candidates in `_candidate_pool` -> shape (n, M)."""
        n = X_arr.shape[0]
        B = (X_arr > 0.5)
        cols = []
        # Group by kind for fast vectorized construction
        if not hasattr(self, "_pool_groups"):
            g_off, g_s1, g_s2, g_xor = [], [], [], []
            for idx, (_, kind, idxs, _) in enumerate(self._candidate_pool):
                if kind == "regime_offset":
                    g_off.append(idx)
                elif kind == "anchor_split_1":
                    g_s1.append((idx, idxs[0], idxs[1]))
                elif kind == "anchor_split":
                    g_s2.append((idx, idxs[0], idxs[1], idxs[2]))
                elif kind == "gated_xor":
                    g_xor.append((idx, idxs[0], idxs[1], idxs[2]))
            self._pool_groups = (
                np.array(g_off, dtype=np.int64),
                np.array(g_s1, dtype=np.int64).reshape(-1, 3) if g_s1 else np.zeros((0, 3), dtype=np.int64),
                np.array(g_s2, dtype=np.int64).reshape(-1, 4) if g_s2 else np.zeros((0, 4), dtype=np.int64),
                np.array(g_xor, dtype=np.int64).reshape(-1, 4) if g_xor else np.zeros((0, 4), dtype=np.int64),
            )
        M = len(self._candidate_pool)
        C = np.zeros((n, M), dtype=np.float64)
        g_off, g_s1, g_s2, g_xor = self._pool_groups
        if len(g_off) > 0:
            C[:, g_off] = 1.0
        if len(g_s1) > 0:
            C[:, g_s1[:, 0]] = X_arr[:, g_s1[:, 1]] * B[:, g_s1[:, 2]]
        if len(g_s2) > 0:
            C[:, g_s2[:, 0]] = X_arr[:, g_s2[:, 1]] * (B[:, g_s2[:, 2]] & B[:, g_s2[:, 3]])
        if len(g_xor) > 0:
            xor_v = np.where(B[:, g_xor[:, 2]] ^ B[:, g_xor[:, 3]], 1.0, -1.0)
            C[:, g_xor[:, 0]] = B[:, g_xor[:, 1]] * xor_v
        return C

    def _try_promote_greedy_uncalibrated(self) -> Optional[StructuralEdit]:
        """Vectorized ablation (`Greedy_N1_ITSA`): promotes the top correlated candidate
        on tiny support without collective MDL or multiplicity-adjusted selection guard."""
        X_arr, r = self._current_residuals()
        active_keys = self._active_keys()
        C = self._eval_candidate_matrix(X_arr)  # (n, M)
        denom = np.sum(C * C, axis=0)
        supp = np.sum(C != 0.0, axis=0)
        cr = C.T @ r  # (M,)
        w = cr / np.maximum(denom + 0.1, 1e-8)
        # RSS drop = 2*w*cr - w^2*denom
        rss_drop = 2.0 * w * cr - (w * w) * denom

        valid = (supp >= 2) & (denom >= 1e-8) & (rss_drop > 2.5 * (self.base_sigma ** 2))
        if not np.any(valid):
            return None
        for idx, (_, kind, idxs, _) in enumerate(self._candidate_pool):
            if (kind, idxs) in active_keys:
                valid[idx] = False
        if not np.any(valid):
            return None
        best_idx = int(np.argmax(np.where(valid, rss_drop, -1.0)))
        name, kind, idxs, ebits = self._candidate_pool[best_idx]
        best_ed = StructuralEdit(
            name=name,
            kind=kind,
            indices=idxs,
            weight=float(w[best_idx]),
            edit_bits=ebits,
            support_n=int(supp[best_idx]),
            mdl_gain_bits=float(rss_drop[best_idx]) / (2.0 * self.base_sigma ** 2 * math.log(2.0)),
            t_stat=0.0,
        )
        self.promoted_edits.append(best_ed)
        self.n_promotions += 1
        self.version += 1
        self._joint_refit_promoted(X_arr, np.asarray(self.seen_y) - np.asarray(self.seen_base))
        return best_ed

    def _try_promote_guarded_mdl(self) -> Optional[StructuralEdit]:
        """Vectorized Collective Prequential MDL + Adaptive Selection-Bit Guard promotion
        (Theorems 14, 15, 21 in `InferenceSelfAbstraction.lean`)."""
        X_arr, r = self._current_residuals()
        n = len(r)
        active_keys = self._active_keys()
        lib_keys = {(e.kind, e.indices) for e in self.soft_library}

        M = max(len(self._candidate_pool), 1)
        alpha_step = 0.01 / max(1, (n // max(self.check_interval, 1)))
        z_bonf = math.sqrt(2.0 * math.log(2.0 * M / max(alpha_step, 1e-9)))

        mad_sigma = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        sigma_noise = max(self.base_sigma, mad_sigma)

        C = self._eval_candidate_matrix(X_arr)  # (n, M)
        nz = C != 0.0
        supp = np.sum(nz, axis=0)
        denom = np.sum(C * C, axis=0)
        cr = C.T @ r
        w_ols = cr / np.maximum(denom, 1e-12)
        t_stat = np.abs(w_ols) * np.sqrt(np.maximum(denom, 0.0)) / max(sigma_noise, 1e-9)

        # Quick vectorized pre-screen before exact LOO computation on passing candidates
        min_req_z = 3.2 if lib_keys else z_bonf
        cand_mask = (supp >= self.min_support) & (denom >= 1e-8) & (t_stat >= min_req_z)
        cand_idxs = np.flatnonzero(cand_mask)
        if len(cand_idxs) == 0:
            return None

        best_net_bits = 0.0
        best_ed: Optional[StructuralEdit] = None
        for idx in cand_idxs:
            name, kind, idxs, raw_ebits = self._candidate_pool[int(idx)]
            if (kind, idxs) in active_keys:
                continue
            is_lib = (kind, idxs) in lib_keys
            req_z = 3.2 if is_lib else z_bonf
            if t_stat[idx] < req_z:
                continue
            c = C[:, idx]
            nzi = nz[:, idx]
            di = float(denom[idx])
            h_ii = (c[nzi] * c[nzi]) / di
            if float(np.max(h_ii)) > 0.5:
                continue
            wi = float(w_ols[idx])
            r_nz = r[nzi]
            r_loo = (r_nz - wi * c[nzi]) / np.maximum(1.0 - h_ii, 1e-6)
            rss_before = float(np.sum(r_nz ** 2))
            rss_loo = float(np.sum(r_loo ** 2))
            gain_bits = (rss_before - rss_loo) / (2.0 * (sigma_noise ** 2) * math.log(2.0))

            ebits = (1.0 + 5.5) if is_lib else raw_ebits
            sel_surcharge = 2.0 if is_lib else self.sel_bits
            net_bits = gain_bits - (ebits + sel_surcharge)
            if net_bits > best_net_bits:
                best_net_bits = net_bits
                best_ed = StructuralEdit(
                    name=name,
                    kind=kind,
                    indices=idxs,
                    weight=wi,
                    edit_bits=ebits,
                    support_n=int(supp[idx]),
                    mdl_gain_bits=gain_bits,
                    t_stat=float(t_stat[idx]),
                )

        if best_ed is not None:
            self.promoted_edits.append(best_ed)
            self.n_promotions += 1
            self.version += 1
            y_minus_base = np.asarray(self.seen_y) - np.asarray(self.seen_base)
            self._joint_refit_promoted(X_arr, y_minus_base)
            if self.bidirectional:
                self._prune_stale_edits(X_arr, y_minus_base, sigma_noise)
        return best_ed
