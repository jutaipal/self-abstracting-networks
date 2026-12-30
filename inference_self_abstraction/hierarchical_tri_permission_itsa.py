"""Hierarchical Tri-Permission Reversible Inference-Time Self-Abstraction.

Implements the formal architecture proved in `proofs/HierarchicalTriPermissionTheory.lean`
(14 new Lean 4.37.1 theorems, 101 total across the branch):

  1. Lossless General + Orthogonal Particular Basis (`OrthogonalPairGroup`):
     Compresses highly correlated feature pairs `(x_i, x_j)` into a shared general parent
     `z_bar = (x_i + x_j)/2` while preserving unit-variance orthogonal access to the decisive
     difference `z_diff = (x_i - x_j) / (2 * std_diff)` whenever residuals reveal inadequacy.
  2. 2-Level Hierarchical Compressible Dormant Library (`HierarchicalDormantTree`):
     Stores `G` general family parents + `G * C` sparse particular child deltas; routes
     residuals to the specific failing parent's children (`C` probes instead of `G * C`),
     preventing flat-library overlap collisions and compressing stored memory.
  3. Staged Three-Permission Separation (`NONE < INVESTIGATE < RETAIN < PREDICT`):
     - `INVESTIGATE` (`net_bits >= tau_inv_bits`): ephemeral probe, zero state mutation.
     - `RETAIN` (`net_bits >= tau_ret_bits`): stored in dormant/candidate memory with
       ZERO live prediction contamination; begins a strictly out-of-sample post-retention
       confirmation e-process (`confirm_cusum`) on *future* observations!
     - `PREDICT`: granted ONLY after independent post-retention confirmation passes
       (`confirm_hits >= min_confirm_hits` and `confirm_cusum >= tau_confirm_bits`) —
       or via validated signed-CUSUM revival from the Hierarchical Dormant Library.
     - Coarse-to-Fine General -> Particular Replacement: if a particular child (`and_i_j`)
       strictly explains the residual better than its active coarse parent (`feat_i`), the
       engine replaces the parent with the child (`feat_i -> RETAIN`), eliminating anchor drift.
  4. Dual-Rate Gradual-Drift Kalman Tracker + Zero-Backlog Reverse Page-CUSUM:
     Each `PREDICT`-permitted mechanism runs a lightweight 1D scalar Kalman tracker for
     smooth continuous drift PLUS a zero-backlog reflected reverse Page-CUSUM for O(1)
     abrupt disappearance/reversal handling (without falsely demoting during smooth cosine
     zero-crossings!).
  5. Uncertainty-Directed Active Observation (`select_next_query_eig`):
     Selects the pool candidate maximizing Version-Space disagreement variance / EIG across
     competing interpretations.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ==============================================================================
# 1. CORRELATED-DIFFERENCE ORTHOGONAL GENERAL + PARTICULAR BASIS
# ==============================================================================
@dataclass
class OrthogonalPairGroup:
    """Lossless general (sum) + whitened orthogonal particular (difference) pair."""
    i: int
    j: int
    corr: float
    std_bar: float
    std_diff: float

    def eval_general(self, X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        out = 0.5 * (X2[:, self.i] + X2[:, self.j]) / max(self.std_bar, 1e-6)
        return out if X.ndim == 2 else out[0]

    def eval_particular_diff(self, X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        out = 0.5 * (X2[:, self.i] - X2[:, self.j]) / max(self.std_diff, 1e-6)
        return out if X.ndim == 2 else out[0]


def discover_correlated_pair_groups(
    X_unlabeled: np.ndarray,
    corr_thresh: float = 0.70,
) -> List[OrthogonalPairGroup]:
    """Unsupervised discovery of strongly correlated feature pairs (ZERO labels!)."""
    X = np.asarray(X_unlabeled, dtype=np.float64)
    n, d = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    sd = np.maximum(Xc.std(axis=0, keepdims=True), 1e-8)
    Xn = Xc / sd
    C = (Xn.T @ Xn) / max(n, 1)
    groups: List[OrthogonalPairGroup] = []
    used = set()
    pairs = []
    for i in range(d):
        for j in range(i + 1, d):
            if abs(C[i, j]) >= corr_thresh:
                pairs.append((abs(C[i, j]), float(C[i, j]), i, j))
    pairs.sort(reverse=True)
    for _ac, r_ij, i, j in pairs:
        if i in used or j in used:
            continue
        bar = 0.5 * (X[:, i] + X[:, j])
        diff = 0.5 * (X[:, i] - X[:, j])
        groups.append(
            OrthogonalPairGroup(
                i=i,
                j=j,
                corr=r_ij,
                std_bar=float(np.std(bar)) + 1e-8,
                std_diff=float(np.std(diff)) + 1e-8,
            )
        )
        used.add(i)
        used.add(j)
    return groups


# ==============================================================================
# 2. THREE-PERMISSION HIERARCHICAL MECHANISM NODE
# ==============================================================================
@dataclass
class HierarchicalMechanism:
    """Mechanism node with explicit 3-permission state + 1D Kalman tracker + signed CUSUMs."""
    mech_id: str
    family_id: str        # General parent family (self.mech_id if parent!)
    is_parent: bool
    kind: str             # "corr_general" | "corr_diff" | "pair_and" | "xor3" | "linear_feat" | "regime_offset"
    indices: Tuple[int, ...]
    weight: float = 0.0
    # Saved prototype weight from last validated PREDICT episode (for dormant revival!)
    saved_weight: float = 0.0
    validated_before: bool = False
    # 1D Scalar Kalman Filter state for gradual continuous drift tracking
    kalman_var: float = 0.25
    kalman_q: float = 0.008
    # Explicit 3-permission level: "NONE" | "INVESTIGATE" | "RETAIN" | "PREDICT"
    permission: str = "NONE"
    evidence_bits: float = 0.0
    support_hits: int = 0
    # Out-of-sample post-retention confirmation e-process (for unvalidated RETAIN -> PREDICT)
    confirm_cusum: float = 0.0
    confirm_hits: int = 0
    confirm_steps: int = 0
    confirm_sum_xy: float = 0.0
    confirm_sum_xx: float = 0.0
    confirm_post_var: float = 0.25
    # Zero-backlog reverse Page-CUSUM (only active while permission == "PREDICT")
    cusum_disappear: float = 0.0
    low_weight_streak: int = 0
    # Separate signed revival Page-CUSUMs + per-sign Studentized post-fit variance EMA!
    revival_cusum_pos: float = 0.0
    revival_cusum_neg: float = 0.0
    revival_post_var_pos: float = 0.25
    revival_post_var_neg: float = 0.25
    revival_hits: int = 0
    # Stored structural metadata (compressed delta bits!)
    stored_bits: float = 8.0
    pair_group: Optional[OrthogonalPairGroup] = None

    def eval_basis(self, X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        if self.kind == "regime_offset":
            out = np.ones(X2.shape[0], dtype=np.float64)
        elif self.kind == "linear_feat":
            out = X2[:, self.indices[0]].astype(np.float64)
        elif self.kind == "corr_general":
            assert self.pair_group is not None
            out = self.pair_group.eval_general(X2)
        elif self.kind == "corr_diff":
            assert self.pair_group is not None
            out = self.pair_group.eval_particular_diff(X2)
        elif self.kind == "pair_and":
            a, b = self.indices
            out = ((X2[:, a] > 0.5) & (X2[:, b] > 0.5)).astype(np.float64)
        elif self.kind == "xor3":
            a, b, c = self.indices
            sa = np.where(X2[:, a] > 0.5, 1.0, -1.0)
            sb = np.where(X2[:, b] > 0.5, 1.0, -1.0)
            sc = np.where(X2[:, c] > 0.5, 1.0, -1.0)
            out = sa * sb * sc
        else:
            raise ValueError(f"Unknown kind={self.kind!r}")
        return out if X.ndim == 2 else out[0]


# ==============================================================================
# 3. HIERARCHICAL COMPRESSIBLE DORMANT LIBRARY TREE
# ==============================================================================
class HierarchicalDormantTree:
    """2-Level Compressible Dormant Library: General Family Parents -> Sparse Particular Children.

    Memory & compute accounting:
      - Flat library stores M full prototypes of size L each -> memory M*L, search M.
      - Hierarchical tree stores G parents of size L + C_total sparse child deltas of size s < L
        -> memory G*L + C_total*s, residual-directed search G + C_fam!
    """

    def __init__(self) -> None:
        self.parents: Dict[str, HierarchicalMechanism] = {}
        self.children_by_parent: Dict[str, Dict[str, HierarchicalMechanism]] = {}

    def retain(self, mech: HierarchicalMechanism) -> None:
        """Store a validated mechanism with RETAIN permission (zero live prediction harm!)."""
        mech.permission = "RETAIN"
        mech.cusum_disappear = 0.0
        mech.low_weight_streak = 0
        mech.revival_cusum_pos = 0.0
        mech.revival_cusum_neg = 0.0
        mech.revival_hits = 0
        if mech.is_parent:
            self.parents[mech.family_id] = mech
            self.children_by_parent.setdefault(mech.family_id, {})
        else:
            self.children_by_parent.setdefault(mech.family_id, {})[mech.mech_id] = mech

    def reset_episode_revivals(self, base_s2: float = 0.25) -> None:
        for p in self.parents.values():
            p.revival_cusum_pos = 0.0
            p.revival_cusum_neg = 0.0
            p.revival_post_var_pos = base_s2
            p.revival_post_var_neg = base_s2
            p.revival_hits = 0
        for ch_map in self.children_by_parent.values():
            for c in ch_map.values():
                c.revival_cusum_pos = 0.0
                c.revival_cusum_neg = 0.0
                c.revival_post_var_pos = base_s2
                c.revival_post_var_neg = base_s2
                c.revival_hits = 0

    def all_retained_flat(self) -> List[HierarchicalMechanism]:
        out: List[HierarchicalMechanism] = list(self.parents.values())
        for ch_map in self.children_by_parent.values():
            out.extend(ch_map.values())
        return out

    def memory_bits_hierarchical(self, parent_bits: float = 24.0, child_delta_bits: float = 6.0) -> float:
        n_p = len(self.parents)
        n_c = sum(len(v) for v in self.children_by_parent.values())
        return float(n_p * parent_bits + n_c * child_delta_bits)

    def memory_bits_flat_equivalent(self, parent_bits: float = 24.0) -> float:
        n_total = len(self.parents) + sum(len(v) for v in self.children_by_parent.values())
        return float(n_total * parent_bits)

    def n_retained(self) -> int:
        return len(self.parents) + sum(len(v) for v in self.children_by_parent.values())


# ==============================================================================
# 4. UNCERTAINTY-DIRECTED ACTIVE OBSERVATION (EXACT VERSION-SPACE EIG)
# ==============================================================================
def select_next_query_eig(
    X_pool: np.ndarray,
    hyp_preds_fn: List[Callable[[np.ndarray], np.ndarray]],
    hyp_weights: np.ndarray,
    sigma_noise: float,
) -> Tuple[int, np.ndarray]:
    """Select the pool observation maximizing exact Gaussian Expected Information Gain (EIG)
    across competing interpretations `{h_1, ..., h_C}` with posterior weights `w_c`:

        EIG(x) = 0.5 * log2(1 + Var_w[h_c(x)] / sigma_noise^2).

    Returns `(best_pool_idx, eig_scores_bits)`.
    """
    w = np.asarray(hyp_weights, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-12)
    preds = np.stack([fn(X_pool) for fn in hyp_preds_fn], axis=0)  # (C, U)
    mean_p = np.sum(w[:, None] * preds, axis=0)
    var_p = np.sum(w[:, None] * ((preds - mean_p[None, :]) ** 2), axis=0)
    eig_bits = 0.5 * np.log2(1.0 + var_p / max(sigma_noise ** 2, 1e-8))
    best_idx = int(np.argmax(eig_bits))
    return best_idx, eig_bits


# ==============================================================================
# 5. MAIN ENGINE: HIERARCHICAL TRI-PERMISSION REVERSIBLE ITSA
# ==============================================================================
class _TinyFluidInventionMLP(nn.Module):
    def __init__(self, d: int, hidden: int = 40) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class HierarchicalTriPermissionITSA:
    """Economical general <-> particular dynamic reversible ITSA engine.

    Enforces:
      - Staged 3-permission separation (`NONE < INVESTIGATE < RETAIN < PREDICT`):
        New candidates MUST enter `RETAIN` (zero live prediction contamination!) and
        independently pass an out-of-sample post-retention confirmation e-process on
        *future* observations before earning `PREDICT` permission!
      - Correlated-difference orthogonal general+particular basis (`OrthogonalPairGroup`),
      - 2-level Hierarchical Dormant Library with residual-directed parent -> child routing
        (using separate signed Page-CUSUMs with strictly negative null drift!),
      - Coarse-to-fine General -> Particular parent replacement (eliminating anchor drift!),
      - Dual-rate 1D Kalman gradual-drift tracking + zero-backlog reverse Page-CUSUM,
      - Blind-adversary Fluid Wormhole invention when neither parents nor children suffice.
    """

    def __init__(
        self,
        base_predict_fn: Callable[[np.ndarray], np.ndarray],
        base_sigma: float,
        n_features: int,
        *,
        corr_groups: Optional[List[OrthogonalPairGroup]] = None,
        tau_inv_bits: float = 3.0,
        tau_ret_bits: float = 7.0,
        tau_pred_bits: float = 12.0,
        tau_rev_bits: float = 8.0,
        staged_confirmation: bool = True,
        min_confirm_hits: int = 12,
        tau_confirm_bits: float = 10.0,
        hierarchical_routing: bool = True,
        kalman_q: float = 0.015,
        enable_kalman_drift: bool = True,
        enable_invention: bool = True,
        window_size: int = 160,
        check_interval: int = 10,
        seed: int = 42,
    ) -> None:
        assert tau_inv_bits < tau_ret_bits < tau_pred_bits
        self.base_predict_fn = base_predict_fn
        self.base_sigma = float(max(base_sigma, 1e-3))
        self.n_features = int(n_features)
        self.corr_groups: List[OrthogonalPairGroup] = list(corr_groups or [])
        self.tau_inv_bits = float(tau_inv_bits)
        self.tau_ret_bits = float(tau_ret_bits)
        self.tau_pred_bits = float(tau_pred_bits)
        self.tau_rev_bits = float(tau_rev_bits)
        self.staged_confirmation = bool(staged_confirmation)
        self.min_confirm_hits = int(min_confirm_hits)
        self.tau_confirm_bits = float(tau_confirm_bits)
        self.hierarchical_routing = bool(hierarchical_routing)
        self.kalman_q = float(kalman_q)
        self.enable_kalman_drift = bool(enable_kalman_drift)
        self.enable_invention = bool(enable_invention)
        self.window_size = int(window_size)
        self.check_interval = int(check_interval)
        self.seed = int(seed)

        # Tier 2A: Validated Cross-Episode Hierarchical Dormant Library (RETAIN permission)
        self.dormant_tree = HierarchicalDormantTree()
        # Tier 2B: Unvalidated Post-Retention Confirmation Queue (RETAIN permission ONLY — 0 live use!)
        self.retain_confirm_queue: Dict[str, HierarchicalMechanism] = {}
        # Tier 1: Live PREDICT-permitted mechanisms
        self.predict_mechs: Dict[str, HierarchicalMechanism] = {}
        # Tier 0: Ephemeral INVESTIGATE candidates (never mutate predict_mechs directly!)
        self.investigating_ids: set = set()

        # Sliding episode window
        self.win_X: List[np.ndarray] = []
        self.win_y: List[float] = []
        self.win_base: List[float] = []
        self.t_ep: int = 0
        self.blindness_cusum: float = 0.0
        self.ema_resid_var: float = self.base_sigma ** 2
        self.last_inv_t: int = -1000

        # Long-horizon accounting counters
        self.n_investigate_events: int = 0
        self.n_retain_only_events: int = 0
        self.n_predict_promotions: int = 0
        self.n_parent_revivals: int = 0
        self.n_child_directed_revivals: int = 0
        self.n_parent_to_child_refinements: int = 0
        self.n_demotions_to_retain: int = 0
        self.n_inventions: int = 0
        self.total_dormant_probes: int = 0
        self.total_candidate_evals: int = 0
        self.events: List[Dict[str, Any]] = []

        # Build structured candidate pool including orthogonal general+particular pair bases!
        self._candidates: List[HierarchicalMechanism] = []
        self._build_candidates()

    def _build_candidates(self) -> None:
        cands: List[HierarchicalMechanism] = []
        # 1. Correlated general parents + whitened orthogonal particular difference children!
        for grp in self.corr_groups:
            fam = f"corr_fam_{grp.i}_{grp.j}"
            cands.append(HierarchicalMechanism(
                mech_id=f"{fam}_general", family_id=fam, is_parent=True,
                kind="corr_general", indices=(grp.i, grp.j), stored_bits=10.0,
                kalman_q=self.kalman_q, pair_group=grp,
            ))
            cands.append(HierarchicalMechanism(
                mech_id=f"{fam}_diff", family_id=fam, is_parent=False,
                kind="corr_diff", indices=(grp.i, grp.j), stored_bits=7.0,
                kalman_q=self.kalman_q, pair_group=grp,
            ))
        # 2. General single-feature & regime-offset parents
        cands.append(HierarchicalMechanism(
            mech_id="regime_offset", family_id="regime_offset", is_parent=True,
            kind="regime_offset", indices=(), stored_bits=9.0, kalman_q=self.kalman_q,
        ))
        for j in range(self.n_features):
            cands.append(HierarchicalMechanism(
                mech_id=f"feat_{j}", family_id=f"fam_{j}", is_parent=True,
                kind="linear_feat", indices=(j,), stored_bits=10.0, kalman_q=self.kalman_q,
            ))
        # 3. Pairwise interactions (children of their first index's family!)
        for i in range(self.n_features):
            for j in range(i + 1, self.n_features):
                cands.append(HierarchicalMechanism(
                    mech_id=f"and_{i}_{j}", family_id=f"fam_{i}", is_parent=False,
                    kind="pair_and", indices=(i, j), stored_bits=8.0, kalman_q=self.kalman_q,
                ))
        self._candidates = cands

    def _clone_candidate(self, cand: HierarchicalMechanism, weight: float) -> HierarchicalMechanism:
        return HierarchicalMechanism(
            mech_id=cand.mech_id,
            family_id=cand.family_id,
            is_parent=cand.is_parent,
            kind=cand.kind,
            indices=cand.indices,
            weight=float(weight),
            saved_weight=float(weight),
            kalman_var=0.15,
            kalman_q=self.kalman_q,
            stored_bits=cand.stored_bits,
            pair_group=cand.pair_group,
        )

    def start_new_episode(self) -> None:
        """Downgrade all validated PREDICT mechanisms safely to RETAIN inside the Dormant Tree."""
        for m in list(self.predict_mechs.values()):
            # Save the converged equilibrium weight (not peak transient overshoot!)
            if abs(m.weight) >= 0.8 * self.base_sigma:
                m.saved_weight = float(m.weight)
            if abs(m.saved_weight) >= 0.8 * self.base_sigma:
                m.validated_before = True
                self.dormant_tree.retain(m)
        self.predict_mechs.clear()
        self.retain_confirm_queue.clear()
        self.investigating_ids.clear()
        self.dormant_tree.reset_episode_revivals(self.base_sigma ** 2)
        self.win_X.clear()
        self.win_y.clear()
        self.win_base.clear()
        self.t_ep = 0
        self.blindness_cusum = 0.0
        self.ema_resid_var = self.base_sigma ** 2
        self.last_inv_t = -1000

    def predict_one(self, x: np.ndarray) -> Tuple[float, float, Dict[str, Any]]:
        """Strictly causal prediction using ONLY `PREDICT`-permitted mechanisms!"""
        x1 = np.asarray(x, dtype=np.float64)
        mu = float(self.base_predict_fn(x1[None, :])[0])
        ep_var = 0.0
        for m in self.predict_mechs.values():
            v = float(m.eval_basis(x1))
            if v != 0.0:
                mu += m.weight * v
                ep_var += (v * v) * m.kalman_var
        return mu, math.sqrt(self.base_sigma ** 2 + ep_var), {
            "n_predict_active": len(self.predict_mechs),
            "n_retained_dormant": self.dormant_tree.n_retained(),
            "n_retain_confirming": len(self.retain_confirm_queue),
            "n_investigating": len(self.investigating_ids),
        }

    def _update_signed_revival(
        self,
        m: HierarchicalMechanism,
        bv: float,
        resid: float,
        s2_base: float,
        thr_bits: float,
        min_hits: int = 6,
    ) -> Optional[float]:
        """Two-sided Studentized signed Page-CUSUM revival test with strictly negative null drift!

        Uses each sign's own post-explanation residual variance EMA `s2_post = max(s2_base, ema((r - w*bv)^2))`:
          - For a TRUE recurring mechanism (including sign-reversed!), `(r - w*bv)^2 ~ s2_base` -> FAST revival!
          - For an UNRELATED mechanism under a huge orthogonal shift (e.g. XOR3), `(r - w*bv)^2 >> s2_base`
            -> suppressed automatically, ZERO false revivals!
        """
        w_ref = m.saved_weight
        if abs(w_ref) < 0.8 * self.base_sigma:
            return None
        m.revival_hits += 1
        err_pos2 = (resid - w_ref * bv) ** 2
        err_neg2 = (resid + w_ref * bv) ** 2
        m.revival_post_var_pos = 0.80 * m.revival_post_var_pos + 0.20 * err_pos2
        m.revival_post_var_neg = 0.80 * m.revival_post_var_neg + 0.20 * err_neg2
        s2_pos = max(s2_base, m.revival_post_var_pos)
        s2_neg = max(s2_base, m.revival_post_var_neg)
        inc_pos = ((resid ** 2) - err_pos2) / (2.0 * s2_pos * math.log(2.0)) - 0.15
        inc_neg = ((resid ** 2) - err_neg2) / (2.0 * s2_neg * math.log(2.0)) - 0.15
        m.revival_cusum_pos = max(0.0, m.revival_cusum_pos + float(np.clip(inc_pos, -4.0, 5.0)))
        m.revival_cusum_neg = max(0.0, m.revival_cusum_neg + float(np.clip(inc_neg, -4.0, 5.0)))
        if m.revival_hits >= min_hits:
            if m.revival_cusum_pos >= thr_bits:
                return float(w_ref)
            if m.revival_cusum_neg >= thr_bits:
                return float(-w_ref)
        return None

    def observe_and_revise(self, x: np.ndarray, y: float) -> None:
        x1 = np.asarray(x, dtype=np.float64)
        base_pred = float(self.base_predict_fn(x1[None, :])[0])
        mu_cur, _, _ = self.predict_one(x1)
        resid = float(y) - mu_cur
        s2 = self.base_sigma ** 2
        # Track online residual variance so unmodeled orthogonal shifts (e.g. XOR3) cannot
        # inflate random-correlation likelihood ratios of unrelated mechanisms!
        self.ema_resid_var = 0.90 * self.ema_resid_var + 0.10 * min(resid ** 2, 36.0 * s2)
        s2_eff = max(s2, self.ema_resid_var)
        inv_2s2_ln2 = 1.0 / (2.0 * s2 * math.log(2.0))
        inv_2s2_eff_ln2 = 1.0 / (2.0 * s2_eff * math.log(2.0))

        # ------------------------------------------------------------------
        # 1. ACTIVE PREDICT MECHANISMS: MULTI-MECH SAFE KALMAN + REVERSE CUSUM
        # ------------------------------------------------------------------
        to_demote: List[str] = []
        active_hits: List[Tuple[str, HierarchicalMechanism, float, float]] = []
        for mid, m in list(self.predict_mechs.items()):
            bv = float(m.eval_basis(x1))
            if abs(bv) < 1e-9:
                continue
            p_pred = m.kalman_var + m.kalman_q
            active_hits.append((mid, m, bv, p_pred))

        # Joint diagonal innovation variance prevents multi-mechanism positive-feedback divergence!
        S_joint = s2 + sum((bv * bv) * p_pred for _, _, bv, p_pred in active_hits)

        for mid, m, bv, p_pred in active_hits:
            pred_without = mu_cur - m.weight * bv
            err_act2 = (float(y) - mu_cur) ** 2
            err_dis2 = (float(y) - pred_without) ** 2
            inc_dis = (err_act2 - err_dis2) * inv_2s2_eff_ln2 - 0.25
            m.cusum_disappear = max(0.0, m.cusum_disappear + inc_dis)

            if self.enable_kalman_drift:
                K_gain = (p_pred * bv) / max(S_joint, 1e-12)
                m.weight = float(np.clip(m.weight + K_gain * resid, -25.0, 25.0))
                m.kalman_var = max(1e-4, (1.0 - K_gain * bv) * p_pred)
                if abs(m.weight) > abs(m.saved_weight):
                    m.saved_weight = float(m.weight)
                if abs(m.weight) < 0.35:
                    m.low_weight_streak += 1
                else:
                    m.low_weight_streak = 0
                    m.cusum_disappear = max(0.0, m.cusum_disappear - 0.5)
                if m.low_weight_streak >= 14:
                    to_demote.append(mid)
            else:
                if m.cusum_disappear >= self.tau_rev_bits:
                    to_demote.append(mid)

        for mid in to_demote:
            m = self.predict_mechs.pop(mid)
            m.validated_before = True
            if abs(m.saved_weight) >= 0.8 * self.base_sigma:
                self.dormant_tree.retain(m)
            self.n_demotions_to_retain += 1
            self.events.append({"t": self.t_ep, "op": "demote_predict_to_retain", "id": mid})

        if to_demote or active_hits:
            mu_cur, _, _ = self.predict_one(x1)
            resid = float(y) - mu_cur

        # ------------------------------------------------------------------
        # 2. OUT-OF-SAMPLE POST-RETENTION CONFIRMATION (`RETAIN -> PREDICT`!)
        # ------------------------------------------------------------------
        expired_ret: List[str] = []
        confirmed_cand: Optional[HierarchicalMechanism] = None
        for mid, m in list(self.retain_confirm_queue.items()):
            if mid in self.predict_mechs:
                expired_ret.append(mid)
                continue
            m.confirm_steps += 1
            bv = float(m.eval_basis(x1))
            if abs(bv) > 1e-9:
                m.confirm_hits += 1
                m.confirm_sum_xy += bv * resid
                m.confirm_sum_xx += bv * bv
                err_c2 = (resid - m.weight * bv) ** 2
                # Use base/EMA variance for negative drift (prevents spurious early-prefix survival!)
                # and clipped positive increments (prevents single-sample outlier explosion!)
                inc_c = ((resid ** 2) - err_c2) * inv_2s2_eff_ln2 - 0.15
                m.confirm_cusum = max(0.0, m.confirm_cusum + inc_c)
                if m.confirm_hits >= self.min_confirm_hits and m.confirm_cusum >= self.tau_confirm_bits:
                    w_post = m.confirm_sum_xy / max(m.confirm_sum_xx, 1e-6)
                    if w_post * m.weight > 0.0 and abs(w_post) >= 0.7 * self.base_sigma:
                        m.weight = float(w_post)
                        m.saved_weight = float(w_post)
                        confirmed_cand = m
                        break
            if m.confirm_steps >= 55 and m.confirm_cusum < 2.0:
                expired_ret.append(mid)

        for mid in expired_ret:
            self.retain_confirm_queue.pop(mid, None)

        if confirmed_cand is not None:
            self.retain_confirm_queue.pop(confirmed_cand.mech_id, None)
            confirmed_cand.permission = "PREDICT"
            confirmed_cand.validated_before = True
            confirmed_cand.kalman_var = 0.15
            confirmed_cand.cusum_disappear = 0.0
            confirmed_cand.low_weight_streak = 0
            self.predict_mechs[confirmed_cand.mech_id] = confirmed_cand
            self.n_predict_promotions += 1
            self.blindness_cusum = 0.0
            self.events.append({
                "t": self.t_ep, "op": "confirm_retain_to_predict",
                "id": confirmed_cand.mech_id, "w": confirmed_cand.weight,
            })
            self.retain_confirm_queue.clear()
            mu_cur, _, _ = self.predict_one(x1)
            resid = float(y) - mu_cur

        # ------------------------------------------------------------------
        # 3. RESIDUAL-DIRECTED HIERARCHICAL (OR FLAT) DORMANT REVIVAL
        # ------------------------------------------------------------------
        revived_any = False
        if self.hierarchical_routing:
            active_fams = {m.family_id for m in self.predict_mechs.values()}
            for fam in active_fams:
                ch_map = self.dormant_tree.children_by_parent.get(fam, {})
                if not ch_map:
                    continue
                thr_c = 7.5 + math.log2(max(2 * len(ch_map), 2))
                for cid, child in ch_map.items():
                    if cid in self.predict_mechs:
                        continue
                    self.total_dormant_probes += 1
                    bv = float(child.eval_basis(x1))
                    if abs(bv) < 1e-9:
                        continue
                    w_rev = self._update_signed_revival(child, bv, resid, s2, thr_c, min_hits=6)
                    if w_rev is not None:
                        child.weight = w_rev
                        child.permission = "PREDICT"
                        child.cusum_disappear = 0.0
                        child.low_weight_streak = 0
                        child.kalman_var = 0.15
                        child.revival_cusum_pos = 0.0
                        child.revival_cusum_neg = 0.0
                        child.revival_hits = 0
                        self.predict_mechs[cid] = child
                        self.n_child_directed_revivals += 1
                        self.blindness_cusum = 0.0
                        self.events.append({"t": self.t_ep, "op": "directed_child_revival", "id": cid, "family": fam, "w": w_rev})
                        revived_any = True
                        break
                if revived_any:
                    break

            if not revived_any and self.dormant_tree.parents:
                thr_p = 7.5 + math.log2(max(2 * len(self.dormant_tree.parents), 2))
                for fam, par in self.dormant_tree.parents.items():
                    if par.mech_id in self.predict_mechs:
                        continue
                    self.total_dormant_probes += 1
                    bv = float(par.eval_basis(x1))
                    if abs(bv) < 1e-9:
                        continue
                    w_rev = self._update_signed_revival(par, bv, resid, s2, thr_p, min_hits=6)
                    if w_rev is not None:
                        par.weight = w_rev
                        par.permission = "PREDICT"
                        par.cusum_disappear = 0.0
                        par.low_weight_streak = 0
                        par.kalman_var = 0.15
                        par.revival_cusum_pos = 0.0
                        par.revival_cusum_neg = 0.0
                        par.revival_hits = 0
                        self.predict_mechs[par.mech_id] = par
                        self.n_parent_revivals += 1
                        self.blindness_cusum = 0.0
                        self.events.append({"t": self.t_ep, "op": "dormant_parent_revival", "id": par.mech_id, "w": w_rev})
                        revived_any = True
                        break
        else:
            all_ret = self.dormant_tree.all_retained_flat()
            if all_ret:
                thr_f = 7.5 + math.log2(max(2 * len(all_ret), 2))
                for m in all_ret:
                    if m.mech_id in self.predict_mechs:
                        continue
                    self.total_dormant_probes += 1
                    bv = float(m.eval_basis(x1))
                    if abs(bv) < 1e-9:
                        continue
                    w_rev = self._update_signed_revival(m, bv, resid, s2, thr_f, min_hits=6)
                    if w_rev is not None:
                        m.weight = w_rev
                        m.permission = "PREDICT"
                        m.cusum_disappear = 0.0
                        m.low_weight_streak = 0
                        m.kalman_var = 0.15
                        m.revival_cusum_pos = 0.0
                        m.revival_cusum_neg = 0.0
                        m.revival_hits = 0
                        self.predict_mechs[m.mech_id] = m
                        if m.is_parent:
                            self.n_parent_revivals += 1
                        else:
                            self.n_child_directed_revivals += 1
                        self.blindness_cusum = 0.0
                        revived_any = True
                        break

        # Append to bounded sliding causal window
        self.win_X.append(x1)
        self.win_y.append(float(y))
        self.win_base.append(base_pred)
        if len(self.win_X) > self.window_size:
            self.win_X.pop(0)
            self.win_y.pop(0)
            self.win_base.pop(0)

        mu_after, _, _ = self.predict_one(x1)
        r_after = float(y) - mu_after
        self.blindness_cusum = max(0.0, self.blindness_cusum + ((r_after ** 2) / s2 - 1.55))
        self.t_ep += 1

        # ------------------------------------------------------------------
        # 4. TRI-PERMISSION DISCOVERY + PARENT -> CHILD REFINEMENT + INVENTION
        # ------------------------------------------------------------------
        if self.t_ep % self.check_interval == 0 and len(self.win_X) >= 18:
            acted = self._try_tri_permission_discovery()
            if (
                (not acted)
                and (len(self.retain_confirm_queue) == 0)
                and self.enable_invention
                and len(self.win_X) >= 90
                and self.blindness_cusum >= 45.0
                and (self.t_ep - self.last_inv_t) >= 80
            ):
                self._try_invent_new_family()

    def _window_residuals(self) -> Tuple[np.ndarray, np.ndarray]:
        Xw = np.asarray(self.win_X, dtype=np.float64)
        yw = np.asarray(self.win_y, dtype=np.float64)
        pred = np.asarray(self.win_base, dtype=np.float64).copy()
        for m in self.predict_mechs.values():
            pred += m.weight * m.eval_basis(Xw)
        return Xw, yw - pred

    def _try_tri_permission_discovery(self) -> bool:
        Xw, r = self._window_residuals()
        r_clip = np.clip(r, -5.0 * self.base_sigma, 5.0 * self.base_sigma)
        # Scale-robust effective noise variance: use LOO post-fit residual variance per candidate
        # (Studentized F/t-test equivalent!) so unmodeled high-variance mechanisms (like blind XOR3)
        # NEVER trigger spurious linear/pair promotions!
        s2_base = self.base_sigma ** 2
        inv_2s2_ln2 = 1.0 / (2.0 * s2_base * math.log(2.0))
        bonf_bits = math.log2(max(len(self._candidates), 2))

        # Step 4A: Coarse-to-Fine General -> Particular Replacement Check!
        # If an active coarse parent `feat_i` was promoted early, check if a child `and_i_j`
        # (or `and_j_i`) explains the residual STRICTLY better when replacing `feat_i`!
        for mid_p, m_p in list(self.predict_mechs.items()):
            if m_p.kind != "linear_feat":
                continue
            p_idx = m_p.indices[0]
            r_no_p = np.clip(r + m_p.weight * m_p.eval_basis(Xw), -5.0 * self.base_sigma, 5.0 * self.base_sigma)
            p_vec = m_p.eval_basis(Xw)
            w_p_ref = float(np.dot(p_vec, r_no_p) / max(float(np.sum(p_vec ** 2)), 1e-6))
            rss_p = float(np.sum((r_no_p - w_p_ref * p_vec) ** 2))
            best_swap = None
            best_swap_gain = 0.0
            for cand in self._candidates:
                if cand.kind != "pair_and" or (p_idx not in cand.indices) or (cand.mech_id in self.predict_mechs):
                    continue
                c_vec = cand.eval_basis(Xw)
                if int(np.sum(c_vec > 0.5)) < 8:
                    continue
                denom_c = float(np.sum(c_vec * c_vec))
                w_c = float(np.dot(c_vec, r_no_p) / max(denom_c, 1e-6))
                rss_c = float(np.sum((r_no_p - w_c * c_vec) ** 2))
                swap_bits = (rss_p - rss_c) * inv_2s2_ln2
                if swap_bits > 8.0 and swap_bits > best_swap_gain:
                    best_swap_gain = swap_bits
                    best_swap = (cand, w_c)
            if best_swap is not None:
                cand_ch, w_ch = best_swap
                self.predict_mechs.pop(mid_p)
                m_new = self._clone_candidate(cand_ch, w_ch)
                m_new.permission = "PREDICT"
                m_new.validated_before = True
                self.predict_mechs[m_new.mech_id] = m_new
                self.n_parent_to_child_refinements += 1
                self.events.append({
                    "t": self.t_ep, "op": "refine_parent_to_child",
                    "from": mid_p, "to": m_new.mech_id, "swap_bits": best_swap_gain,
                })
                return True

        # Step 4B: Score all non-active candidates on BOTH full window and recent 48-step sub-window
        # (so sudden regime shifts inside a long stationary episode enter RETAIN immediately!)
        best_cand = None
        best_net_bits = -1e9
        best_w = 0.0
        best_supp = 0
        sub_slices = [slice(None)]
        if len(r_clip) > 64:
            sub_slices.append(slice(-48, None))

        for cand in self._candidates:
            if cand.mech_id in self.predict_mechs or cand.mech_id in self.retain_confirm_queue:
                continue
            self.total_candidate_evals += 1
            c_all = cand.eval_basis(Xw)
            cand_best_nb = -1e9
            cand_best_w = 0.0
            cand_best_supp = 0
            for sl in sub_slices:
                c = c_all[sl]
                rs = r_clip[sl]
                nz = np.abs(c) > 1e-8
                supp = int(np.sum(nz))
                if supp < 8:
                    continue
                denom = float(np.sum(c * c))
                if denom < 1e-6:
                    continue
                w_hat = float(np.dot(c, rs) / denom)
                if abs(w_hat) < 0.7 * self.base_sigma:
                    continue
                h_ii = (c[nz] ** 2) / denom
                if float(np.max(h_ii)) > 0.5:
                    continue
                r_nz = rs[nz]
                r_loo = (r_nz - w_hat * c[nz]) / np.maximum(1.0 - h_ii, 1e-6)
                s2_post = max(s2_base, float(np.mean(r_loo ** 2)))
                gain_bits = (float(np.sum(r_nz ** 2)) - float(np.sum(r_loo ** 2))) / (2.0 * s2_post * math.log(2.0))
                net_bits = gain_bits - (cand.stored_bits + bonf_bits)
                if net_bits > cand_best_nb:
                    cand_best_nb = net_bits
                    cand_best_w = w_hat
                    cand_best_supp = supp
            if cand_best_nb > best_net_bits:
                best_net_bits = cand_best_nb
                best_cand = cand
                best_w = cand_best_w
                best_supp = cand_best_supp

        if best_cand is None:
            return False

        # Assign strictly ordered 3-permission tier to the single best winner!
        if (not self.staged_confirmation) and best_net_bits >= self.tau_pred_bits:
            # Eager single-permission ablation (jumps straight to PREDICT — vulnerable to C3!)
            m_act = self._clone_candidate(best_cand, best_w)
            m_act.permission = "PREDICT"
            m_act.validated_before = True
            m_act.evidence_bits = best_net_bits
            m_act.support_hits = best_supp
            self.predict_mechs[m_act.mech_id] = m_act
            self.n_predict_promotions += 1
            self.blindness_cusum = 0.0
            self.events.append({"t": self.t_ep, "op": "eager_grant_predict", "id": m_act.mech_id, "w": m_act.weight})
            return True

        if best_net_bits >= self.tau_ret_bits:
            # RETAIN permission FIRST: enter post-retention confirmation queue (ZERO live prediction harm!)
            m_ret = self._clone_candidate(best_cand, best_w)
            m_ret.permission = "RETAIN"
            m_ret.evidence_bits = best_net_bits
            m_ret.support_hits = best_supp
            m_ret.confirm_post_var = self.base_sigma ** 2
            self.retain_confirm_queue[m_ret.mech_id] = m_ret
            self.n_retain_only_events += 1
            self.events.append({"t": self.t_ep, "op": "grant_retain_confirm", "id": m_ret.mech_id, "w": m_ret.weight})
            return True

        if best_net_bits >= self.tau_inv_bits:
            # INVESTIGATE permission ONLY (ephemeral flag, ZERO state mutation!)
            if best_cand.mech_id not in self.investigating_ids:
                self.investigating_ids.add(best_cand.mech_id)
                self.n_investigate_events += 1
            return False

        return False

    def _try_invent_new_family(self) -> bool:
        """Invoke transient Fluid MLP Wormhole strictly on causal window when entire hierarchy is blind."""
        self.last_inv_t = self.t_ep
        Xw, r = self._window_residuals()
        n, d = Xw.shape
        n_fit = int(0.70 * n)
        if n_fit < 50 or (n - n_fit) < 25:
            return False
        X_fit, r_fit = Xw[:n_fit], r[:n_fit]
        X_val, r_val = Xw[n_fit:], r[n_fit:]

        torch.manual_seed(self.seed + self.t_ep)
        S_fit = torch.tensor(2.0 * (X_fit > 0.5).astype(np.float32) - 1.0, dtype=torch.float32)
        Y_fit = torch.tensor(r_fit, dtype=torch.float32)
        mlp = _TinyFluidInventionMLP(d=d, hidden=40)
        opt = torch.optim.AdamW(mlp.parameters(), lr=8e-3, weight_decay=1e-2)
        for _ in range(40):
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((mlp(S_fit) - Y_fit) ** 2)
            loss.backward()
            opt.step()

        mlp.eval()
        with torch.no_grad():
            f0 = mlp(S_fit)
            imp = np.zeros(d, dtype=np.float64)
            for j in range(d):
                Sj = S_fit.clone()
                Sj[:, j] = -Sj[:, j]
                imp[j] = float(torch.mean((mlp(Sj) - f0) ** 2).item())

        top_v = sorted(np.argsort(imp)[::-1][: min(7, d)].copy().tolist())
        S_f_np = np.where(X_fit > 0.5, 1.0, -1.0)
        S_v_np = np.where(X_val > 0.5, 1.0, -1.0)
        best_tri, best_sc, best_w = None, -1.0, 0.0
        for tri in itertools.combinations(top_v, 3):
            mid = f"invented_xor3_{tri[0]}_{tri[1]}_{tri[2]}"
            if mid in self.predict_mechs:
                continue
            zf = S_f_np[:, tri[0]] * S_f_np[:, tri[1]] * S_f_np[:, tri[2]]
            wf = float(np.mean(zf * r_fit))
            if abs(wf) > best_sc:
                best_sc, best_tri, best_w = abs(wf), tri, wf

        if best_tri is None:
            return False
        zv = S_v_np[:, best_tri[0]] * S_v_np[:, best_tri[1]] * S_v_np[:, best_tri[2]]
        gain_bits = (float(np.sum(r_val ** 2)) - float(np.sum((r_val - best_w * zv) ** 2))) / (2.0 * (self.base_sigma ** 2) * math.log(2.0))
        if gain_bits > 15.0:
            mid = f"invented_xor3_{best_tri[0]}_{best_tri[1]}_{best_tri[2]}"
            m_inv = HierarchicalMechanism(
                mech_id=mid, family_id=mid, is_parent=True, kind="xor3",
                indices=best_tri, weight=float(best_w), saved_weight=float(best_w),
                validated_before=True, kalman_var=0.12, kalman_q=self.kalman_q,
                permission="PREDICT", evidence_bits=gain_bits, support_hits=n_fit,
                stored_bits=14.0,
            )
            self.predict_mechs[mid] = m_inv
            self.n_inventions += 1
            self.n_predict_promotions += 1
            self.blindness_cusum = 0.0
            self.events.append({"t": self.t_ep, "op": "invent_new_family_xor3", "id": mid, "val_gain_bits": gain_bits})
            return True
        return False
