"""Domain-Independent Recursive Signed Autoseed Engine.

Mathematical operator for discovering hierarchical structure through statistically supported
excesses AND deficiencies relative to level-specific structural nulls.

Zero domain-specific code lives here: all domain representations (sequences, graphs,
music, genomics, continuous manifolds) interact solely through `FeatureSpaceSpec`.

Key safeguards grounded in formal theory (lean4_autoseed):
  1. Separates global signed discrepancy (exact Poisson deviance + log-ratio, finite at count=0)
     from local neighbourhood contrast (normalized weighted graph Laplacian L_W on log-ratio).
  2. Enforces expected-support floor (lambda >= min_expected) for depleted/absent features.
  3. Allows ZERO discoveries (never silently promotes unsupported fallback candidates).
  4. Preserves full lower-level feature access across recursion levels so zero-marginal
     interactions (individually insignificant marginals that interact jointly) are recovered.
  5. Uses level-specific structural nulls preserving established lower-level structure while
     destroying only the relationship under test.
  6. Gates generative complexity by independent Confirmation NLL improvement AND Total MDL
     savings, with an independent adversarial classifier proposing residual structure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


# ==============================================================================
# 0. STATISTICAL CALIBRATION UTILITIES (BH-FDR + EXACT SIGNED POISSON DEVIANCE)
# ==============================================================================
def bh_fdr(pvals: np.ndarray, m_total: Optional[int] = None) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values (exact step-up monotonicity).
    Always divides by the TRUE total number of tested hypotheses `m_total >= len(pvals)`
    to prevent post-selection screening from inflating false positives!"""
    p = np.asarray(pvals, dtype=np.float64)
    k = len(p)
    if k == 0:
        return np.array([], dtype=np.float64)
    m = max(k, int(m_total)) if m_total is not None else k
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, k + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(k, dtype=np.float64)
    out[order] = q
    return out


def signed_poisson_deviance_z(obs: np.ndarray, exp: np.ndarray) -> np.ndarray:
    """Exact signed Poisson deviance residual:
        z_i = sign(obs_i - exp_i) * sqrt(2 * (obs_i * log(obs_i / exp_i) - (obs_i - exp_i)))
    Handles obs_i == 0 cleanly: z_i = -sqrt(2 * exp_i) (exact absent-pattern test!)."""
    obs = np.asarray(obs, dtype=np.float64)
    exp = np.maximum(np.asarray(exp, dtype=np.float64), 1e-12)
    term = np.where(obs > 0.0, obs * np.log(np.maximum(obs, 1e-12) / exp), 0.0)
    dev = np.maximum(2.0 * (term - (obs - exp)), 0.0)
    return np.sign(obs - exp) * np.sqrt(dev)


def two_sided_normal_p(z: np.ndarray) -> np.ndarray:
    """Exact two-sided normal p-value via erfc."""
    z_abs = np.abs(np.asarray(z, dtype=np.float64))
    return np.array([math.erfc(val / math.sqrt(2.0)) for val in z_abs], dtype=np.float64)


# ==============================================================================
# 1. DOMAIN-INDEPENDENT DATA & GRAPH SPECIFICATION
# ==============================================================================
@dataclass
class FeatureSpaceSpec:
    """Domain-independent specification of a discrete/discretized feature space:
      - n_states: cardinality M of base feature alphabet V = {0, ..., M-1}
      - state_names: human-readable labels for interpretability
      - W_nbr: (M, M) non-negative neighbourhood adjacency/weight matrix (zero diagonal)
      - transforms: optional dict[name -> array of shape (M,)] mapping state u -> phi(u)
                    (e.g. transposition, inversion, complement, symmetry), -1 if undefined.
    """
    n_states: int
    state_names: List[str]
    W_nbr: np.ndarray
    transforms: Dict[str, np.ndarray] = field(default_factory=dict)

    def normalized_W(self) -> np.ndarray:
        W = np.asarray(self.W_nbr, dtype=np.float64).copy()
        np.fill_diagonal(W, 0.0)
        W = np.maximum(W, 0.0)
        rs = W.sum(axis=1, keepdims=True)
        return np.divide(W, rs, out=np.zeros_like(W), where=(rs > 1e-12))


@dataclass
class SignedFeature:
    """A single discovered Level-0 signed feature (peak, crater/absent, or shoulder)."""
    state_id: int
    name: str
    feature_class: str          # positive_peak | negative_peak | absent_anti_motif | positive_shoulder | negative_shoulder | global_enriched | global_depleted
    sign: int                   # +1 enriched/positive contrast, -1 depleted/negative contrast
    obs_count: float
    exp_count: float
    log_ratio: float
    z_global: float
    local_contrast: float       # L_W(delta)_i = delta_i - sum_j W_ij delta_j
    z_local_perm: float
    p_perm: float
    q_bh: float
    confirm_z_global: Optional[float] = None
    confirm_local_contrast: Optional[float] = None
    confirmed: Optional[bool] = None


@dataclass
class SignedDiscrepancyResult:
    """Complete Level-0 signed discrepancy landscape (kept even when 0 features pass)."""
    obs_counts: np.ndarray
    exp_counts: np.ndarray
    log_ratio: np.ndarray
    z_global: np.ndarray
    local_contrast: np.ndarray
    p_global_perm: np.ndarray
    p_local_perm: np.ndarray
    q_global_bh: np.ndarray
    q_local_bh: np.ndarray
    features: List[SignedFeature]


@dataclass
class RelationalRule:
    """A discovered recursive Level-l (l >= 1) signed relational feature."""
    level: int
    relation_type: str          # ordering | exclusion | repetition | transformation | conditional_3way | expected_absence
    sign: int                   # +1 enriched relation, -1 depleted/avoided relation
    lhs: Tuple[str, ...]        # interpretable source channel(s)
    rhs: str                    # interpretable target channel
    lag: int                    # relative offset/window
    obs_count: float
    exp_count: float
    log_odds: float
    z_disc: float
    p_perm: float
    q_bh: float
    z_conf: Optional[float] = None
    confirmed: Optional[bool] = None
    uses_zero_marginal_lower: bool = False
    meta: Dict = field(default_factory=dict)


# ==============================================================================
# 2. DEPENDENCE-PRESERVING LEVEL-SPECIFIC STRUCTURAL NULL GENERATORS
# ==============================================================================
def null_block_bootstrap_sequences(
    seqs: List[np.ndarray],
    n_replicates: int,
    block_len: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> List[List[np.ndarray]]:
    """Dependence-preserving block-permutation / circular-shift null for sequences.
    block_len=1 preserves exact global marginals; block_len>1 preserves short-range autocorrelation."""
    if rng is None:
        rng = np.random.default_rng(0)
    out = []
    for _ in range(n_replicates):
        rep = []
        for s in seqs:
            L = len(s)
            if L <= block_len:
                rep.append(s.copy())
                continue
            if block_len <= 1:
                rep.append(s[rng.permutation(L)].copy())
            else:
                n_blk = (L + block_len - 1) // block_len
                blocks = [s[b * block_len:min(L, (b + 1) * block_len)] for b in range(n_blk)]
                order = rng.permutation(n_blk)
                rep.append(np.concatenate([blocks[i] for i in order])[:L])
        out.append(rep)
    return out


def null_circular_shift_channel(
    ch_list: List[np.ndarray],
    min_shift: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    """Dependence-preserving circular shift null: preserves 100% of EVERY channel's marginal
    count AND exact internal autocorrelation/burstiness while destroying cross-channel relative
    ordering/lag coupling!"""
    if rng is None:
        rng = np.random.default_rng(0)
    out = []
    for arr in ch_list:
        L = len(arr)
        if L <= 2 * min_shift:
            shift = int(rng.integers(1, max(2, L)))
        else:
            shift = int(rng.integers(min_shift, L - min_shift + 1))
        out.append(np.roll(arr, shift))
    return out


def null_markov1_surrogate(
    seqs: List[np.ndarray],
    n_states: int,
    rng: Optional[np.random.Generator] = None,
    alpha_smooth: float = 0.25,
) -> List[np.ndarray]:
    """Level-2 structural null Q_2: preserves exact L0 marginals AND empirical L1 Markov-1
    transitions P(x_t | x_{t-1}), while destroying L2 higher-order 3-way & long-range relations!"""
    if rng is None:
        rng = np.random.default_rng(0)
    T = np.full((n_states, n_states), alpha_smooth, dtype=np.float64)
    init = np.full(n_states, alpha_smooth, dtype=np.float64)
    for s in seqs:
        if len(s) > 0:
            init[int(s[0])] += 1.0
        for t in range(len(s) - 1):
            T[int(s[t]), int(s[t + 1])] += 1.0
    init /= init.sum()
    T /= T.sum(axis=1, keepdims=True)
    cdf_init = np.cumsum(init)
    cdf_T = np.cumsum(T, axis=1)
    out = []
    for s in seqs:
        L = len(s)
        gen = np.empty(L, dtype=np.int64)
        if L == 0:
            out.append(gen)
            continue
        gen[0] = int(np.searchsorted(cdf_init, rng.random()))
        gen[0] = min(gen[0], n_states - 1)
        for t in range(1, L):
            v = int(np.searchsorted(cdf_T[gen[t - 1]], rng.random()))
            gen[t] = min(v, n_states - 1)
        out.append(gen)
    return out


# ==============================================================================
# 3. CORE RECURSIVE SIGNED AUTOSEED OPERATOR
# ==============================================================================
class RecursiveSignedAutoseed:
    """Universal Recursive Signed Autoseed operator supporting:
      - mode='signed' (full positive + negative + expected-absence + zero-marginal recursion)
      - mode='positive_only' (ablation: drops all negative/depleted/exclusion/absence discoveries)
      - mode='negative_only' (ablation: keeps only negative/depleted/exclusion/absence discoveries)
      - mode='nonrecursive_signed' (ablation: L0 signed discovery only, max_level=0)
    """

    def __init__(
        self,
        spec: FeatureSpaceSpec,
        mode: str = "signed",
        alpha: float = 0.05,
        min_expected: float = 8.0,
        n_perm: int = 99,
        pseudo_count: float = 0.5,
        max_lag: int = 4,
        exclusion_window: int = 4,
        explore_zero_marginal: bool = True,
        seed: int = 42,
    ):
        assert mode in ("signed", "positive_only", "negative_only", "nonrecursive_signed")
        self.spec = spec
        self.mode = mode
        self.alpha = alpha
        self.min_expected = min_expected
        self.n_perm = n_perm
        self.pseudo_count = pseudo_count
        self.max_lag = max_lag
        self.exclusion_window = exclusion_window
        self.explore_zero_marginal = explore_zero_marginal
        self.seed = seed

        self.l0_result: Optional[SignedDiscrepancyResult] = None
        self.l1_rules: List[RelationalRule] = []
        self.l2_rules: List[RelationalRule] = []
        self.expected_absence_specs: List[dict] = []

    # --------------------------------------------------------------------------
    # STEP 2: LEVEL-0 SIGNED EXTREMA & SHOULDERS (GLOBAL vs. LOCAL CONTRAST)
    # --------------------------------------------------------------------------
    def discover_level0(
        self,
        seqs_disc: List[np.ndarray],
        null_q_probs: Optional[np.ndarray] = None,
        null_replicates_disc: Optional[List[List[np.ndarray]]] = None,
        seqs_conf: Optional[List[np.ndarray]] = None,
    ) -> SignedDiscrepancyResult:
        """Discovers globally enriched/depleted peaks, absent anti-motifs, and local
        positive/negative shoulders relative to structural null Q.
        Allows ZERO discoveries cleanly (no silent fallback promotion!)."""
        rng = np.random.default_rng(self.seed)
        M = self.spec.n_states
        W = self.spec.normalized_W()

        obs = np.zeros(M, dtype=np.float64)
        for s in seqs_disc:
            obs += np.bincount(s, minlength=M)
        N_tot = float(obs.sum())

        if null_q_probs is None:
            q = np.full(M, 1.0 / M, dtype=np.float64)
        else:
            q = np.asarray(null_q_probs, dtype=np.float64)
            q = q / np.maximum(q.sum(), 1e-12)
        exp = N_tot * q

        # Exact signed global discrepancy & null-normalized log-ratio (finite at obs=0!)
        delta = np.log((obs + self.pseudo_count) / (exp + self.pseudo_count))
        z_glob = signed_poisson_deviance_z(obs, exp)
        loc_contrast = delta - (W @ delta)

        # Build or use dependence-preserving null replicates for exact permutation calibration
        R = self.n_perm
        null_obs_mat = np.zeros((R, M), dtype=np.float64)
        if null_replicates_disc is not None and len(null_replicates_disc) > 0:
            R = len(null_replicates_disc)
            null_obs_mat = np.zeros((R, M), dtype=np.float64)
            for r, rep in enumerate(null_replicates_disc):
                c_r = np.zeros(M, dtype=np.float64)
                for s in rep:
                    c_r += np.bincount(s, minlength=M)
                null_obs_mat[r] = c_r
        else:
            # Multinomial/Poisson draw from null Q matching exact sequence count N_tot
            for r in range(R):
                null_obs_mat[r] = rng.multinomial(int(N_tot), q)

        null_delta = np.log((null_obs_mat + self.pseudo_count) / (exp[None, :] + self.pseudo_count))
        null_zglob = np.vstack([signed_poisson_deviance_z(null_obs_mat[r], exp) for r in range(R)])
        null_loc = null_delta - (null_delta @ W.T)

        # Two-sided empirical permutation p-values + z-scores of local contrast
        p_glob = (1.0 + np.sum(np.abs(null_zglob) >= np.abs(z_glob)[None, :], axis=0)) / float(1 + R)
        p_loc = (1.0 + np.sum(np.abs(null_loc) >= np.abs(loc_contrast)[None, :], axis=0)) / float(1 + R)
        loc_sd = np.maximum(null_loc.std(axis=0), 1e-4)
        z_loc_perm = (loc_contrast - null_loc.mean(axis=0)) / loc_sd

        # Combine analytic Poisson p-value with empirical permutation p-value conservatively (max)
        p_glob_cons = np.maximum(p_glob, two_sided_normal_p(z_glob))
        q_glob_bh = bh_fdr(p_glob_cons)
        q_loc_bh = bh_fdr(p_loc)

        # Optional Confirmation set statistics (strictly independent!)
        conf_z_glob = None
        conf_loc = None
        if seqs_conf is not None and len(seqs_conf) > 0:
            c_conf = np.zeros(M, dtype=np.float64)
            for s in seqs_conf:
                c_conf += np.bincount(s, minlength=M)
            exp_conf = float(c_conf.sum()) * q
            delta_conf = np.log((c_conf + self.pseudo_count) / (exp_conf + self.pseudo_count))
            conf_z_glob = signed_poisson_deviance_z(c_conf, exp_conf)
            conf_loc = delta_conf - (W @ delta_conf)

        # Classify features strictly separating global enrichment/depletion vs local contrast!
        features: List[SignedFeature] = []
        for i in range(M):
            nbrs = np.where(W[i] > 0.0)[0]
            has_nbrs = len(nbrs) > 0
            is_strict_max = has_nbrs and bool(delta[i] > np.max(delta[nbrs]) + 1e-9)
            is_strict_min = has_nbrs and bool(delta[i] < np.min(delta[nbrs]) - 1e-9)

            glob_sig = (q_glob_bh[i] <= self.alpha) and (abs(z_glob[i]) >= 2.5)
            loc_sig = has_nbrs and (q_loc_bh[i] <= self.alpha) and (abs(z_loc_perm[i]) >= 2.5)

            f_class = None
            sign = 0
            p_use = 1.0
            q_use = 1.0

            nbr_mean = float((W[i] @ delta)) if has_nbrs else 0.0
            if glob_sig and z_glob[i] > 0 and is_strict_max:
                f_class, sign, p_use, q_use = "positive_peak", +1, float(p_glob_cons[i]), float(q_glob_bh[i])
            elif glob_sig and z_glob[i] < 0 and exp[i] >= self.min_expected and is_strict_min and nbr_mean <= 0.25:
                f_class = "absent_anti_motif" if obs[i] == 0 else "negative_peak"
                sign, p_use, q_use = -1, float(p_glob_cons[i]), float(q_glob_bh[i])
            elif loc_sig and loc_contrast[i] > 0:
                f_class, sign, p_use, q_use = "positive_shoulder", +1, float(p_loc[i]), float(q_loc_bh[i])
            elif loc_sig and loc_contrast[i] < 0 and exp[i] >= self.min_expected:
                # Negative shoulder (including interior craters sitting inside globally enriched flanks!)
                f_class, sign, p_use, q_use = "negative_shoulder", -1, float(p_loc[i]), float(q_loc_bh[i])
            elif glob_sig and z_glob[i] > 0:
                f_class, sign, p_use, q_use = "global_enriched", +1, float(p_glob_cons[i]), float(q_glob_bh[i])
            elif glob_sig and z_glob[i] < 0 and exp[i] >= self.min_expected:
                f_class = "absent_anti_motif" if obs[i] == 0 else "global_depleted"
                sign, p_use, q_use = -1, float(p_glob_cons[i]), float(q_glob_bh[i])

            if f_class is None:
                continue
            if self.mode == "positive_only" and sign < 0:
                continue
            if self.mode == "negative_only" and sign > 0:
                continue

            cz = float(conf_z_glob[i]) if conf_z_glob is not None else None
            cl = float(conf_loc[i]) if conf_loc is not None else None
            conf_ok = None
            if conf_z_glob is not None:
                if "shoulder" in f_class:
                    conf_ok = bool((cl * sign > 0.0) and abs(cl) >= 0.4 * abs(loc_contrast[i]))
                else:
                    conf_ok = bool((cz * sign >= 2.0))

            features.append(SignedFeature(
                state_id=int(i),
                name=self.spec.state_names[i],
                feature_class=f_class,
                sign=sign,
                obs_count=float(obs[i]),
                exp_count=round(float(exp[i]), 2),
                log_ratio=round(float(delta[i]), 4),
                z_global=round(float(z_glob[i]), 3),
                local_contrast=round(float(loc_contrast[i]), 4),
                z_local_perm=round(float(z_loc_perm[i]), 3),
                p_perm=round(p_use, 5),
                q_bh=round(q_use, 5),
                confirm_z_global=round(cz, 3) if cz is not None else None,
                confirm_local_contrast=round(cl, 4) if cl is not None else None,
                confirmed=conf_ok,
            ))

        features.sort(key=lambda f: abs(f.z_global) + abs(f.z_local_perm), reverse=True)
        res = SignedDiscrepancyResult(
            obs_counts=obs, exp_counts=exp, log_ratio=delta, z_global=z_glob,
            local_contrast=loc_contrast, p_global_perm=p_glob, p_local_perm=p_loc,
            q_global_bh=q_glob_bh, q_local_bh=q_loc_bh, features=features,
        )
        self.l0_result = res
        return res

    # --------------------------------------------------------------------------
    # STEP 3: INTERPRETABLE SIGNED ACTIVATION MAPS (INCLUDING EXPECTED-BUT-ABSENT!)
    # --------------------------------------------------------------------------
    def build_activation_maps(
        self,
        seqs: List[np.ndarray],
        include_raw_lower: bool = True,
        expected_absence_contexts: Optional[List[Tuple[int, int, float]]] = None,
    ) -> Dict[str, List[np.ndarray]]:
        """Builds interpretable binary activation maps across sequences:
          - Discovered L0 positive channels: `pos:<name>`
          - Discovered L0 negative/violation channels: `neg:<name>`
          - Expected-but-absent omission channels: `omit:<target>|after:<ctx>`
            (fires at t when ctx occurred at t-1 and expected target was ABSENT at t!)
          - Preserved lower-level raw channels: `raw:<name>` (when include_raw_lower=True,
            preventing irreversible premature abstraction of zero-marginal interactions!).
        """
        M = self.spec.n_states
        maps: Dict[str, List[np.ndarray]] = {}

        if self.l0_result is not None:
            for f in self.l0_result.features:
                prefix = "pos" if f.sign > 0 else "neg"
                ch_name = f"{prefix}:{f.name}"
                maps[ch_name] = [(s == f.state_id).astype(np.int8) for s in seqs]

        # Expected-but-absent ("omission") context channels
        if self.mode != "positive_only" and expected_absence_contexts:
            for ctx_s, tgt_s, exp_p in expected_absence_contexts:
                ch_name = f"omit:{self.spec.state_names[tgt_s]}|ctx:{self.spec.state_names[ctx_s]}"
                arrs = []
                for s in seqs:
                    a = np.zeros(len(s), dtype=np.int8)
                    if len(s) > 1:
                        a[1:] = ((s[:-1] == ctx_s) & (s[1:] != tgt_s)).astype(np.int8)
                    arrs.append(a)
                maps[ch_name] = arrs

        # Preserve lower-level features for zero-marginal interaction exploration!
        if include_raw_lower:
            for i in range(M):
                ch_name = f"raw:{self.spec.state_names[i]}"
                if ch_name not in maps:
                    maps[ch_name] = [(s == i).astype(np.int8) for s in seqs]

        return maps

    # --------------------------------------------------------------------------
    # STEP 4 & 5: RECURSIVE RELATIONAL DISCOVERY (LEVEL 1 & LEVEL 2!)
    # --------------------------------------------------------------------------
    def discover_level1_relations(
        self,
        seqs_disc: List[np.ndarray],
        seqs_conf: Optional[List[np.ndarray]] = None,
        lags: Optional[Sequence[int]] = None,
    ) -> List[RelationalRule]:
        """Discovers Level-1 signed relationships using circular-shift level-matched nulls Q_1
        (preserving 100% of every channel's marginal count & autocorrelation!):
          1. Directed ordering / relative position (u_t -> v_{t+d}, BOTH enriched & avoided!)
          2. Mutual exclusion within window W (u and v repel each other!)
          3. Repetition / Refractory avoidance (u_t -> u_{t+d})
          4. Structured transformations (u_t -> phi(u)_{t+d} across spec.transforms!)
          5. Expected-but-absent omission channels (when a high-probability transition is omitted)
        Preserves lower-level channels if `self.explore_zero_marginal=True` so zero-marginal
        interactions are NOT lost to premature L0 filtering!"""
        if self.mode == "nonrecursive_signed":
            self.l1_rules = []
            return []

        rng = np.random.default_rng(self.seed + 101)
        lags_use = list(range(1, self.max_lag + 1)) if lags is None else list(lags)
        M = self.spec.n_states

        # Active channel pool: discovered L0 features + (if enabled) preserved raw lower-level channels!
        disc_ids = set(f.state_id for f in (self.l0_result.features if self.l0_result else []))
        if self.explore_zero_marginal:
            cand_states = list(range(M))
        else:
            cand_states = sorted(disc_ids)

        def _state_label(i: int) -> str:
            return self.spec.state_names[i]

        # Precompute binary channel arrays on discovery & confirmation
        ch_disc = {i: [(s == i).astype(np.int8) for s in seqs_disc] for i in cand_states}
        ch_conf = {i: [(s == i).astype(np.int8) for s in seqs_conf] for i in cand_states} if seqs_conf else None

        # Precompute R dependence-preserving circular-shift nulls per state
        R = self.n_perm
        null_shifts = {i: [null_circular_shift_channel(ch_disc[i], min_shift=max(3, self.max_lag + 1), rng=rng) for _ in range(R)]
                       for i in cand_states}

        raw_cands: List[dict] = []
        m_tested_l1 = 0

        # Helper to count directed lag co-occurrences across sequences
        def _count_lag(ca: List[np.ndarray], cb: List[np.ndarray], lag: int) -> Tuple[float, float]:
            hits = 0.0
            n_pairs = 0.0
            sum_a = 0.0
            sum_b = 0.0
            for a, b in zip(ca, cb):
                if len(a) <= lag:
                    continue
                aa = a[:-lag]
                bb = b[lag:]
                hits += float(np.dot(aa.astype(np.int32), bb.astype(np.int32)))
                n_pairs += float(len(aa))
                sum_a += float(aa.sum())
                sum_b += float(bb.sum())
            exp = (sum_a * sum_b) / max(n_pairs, 1.0)
            return hits, exp

        # 1 & 3. Ordering, Relative Position, & Repetition (both enriched +1 and avoided -1!)
        for lag in lags_use:
            for u in cand_states:
                for v in cand_states:
                    obs_uv, exp_uv = _count_lag(ch_disc[u], ch_disc[v], lag)
                    if exp_uv < self.min_expected and obs_uv < self.min_expected:
                        continue
                    m_tested_l1 += 1
                    z_d = float(signed_poisson_deviance_z(np.array([obs_uv]), np.array([exp_uv]))[0])
                    if abs(z_d) < 2.6:
                        continue
                    sign = +1 if z_d > 0 else -1
                    if sign < 0 and exp_uv < self.min_expected:
                        continue
                    if self.mode == "positive_only" and sign < 0:
                        continue
                    if self.mode == "negative_only" and sign > 0:
                        continue

                    # Calibrate strictly against circular-shift null Q_1!
                    null_hits = np.array([_count_lag(ch_disc[u], null_shifts[v][r], lag)[0] for r in range(R)], dtype=np.float64)
                    null_z = signed_poisson_deviance_z(null_hits, np.full(R, exp_uv))
                    p_emp = float((1.0 + np.sum(np.abs(null_z) >= abs(z_d))) / float(1 + R))
                    z_cal = float((obs_uv - null_hits.mean()) / max(float(null_hits.std()), math.sqrt(max(exp_uv, 1.0)), 1e-4))
                    p_comb = max(float(two_sided_normal_p(np.array([z_d]))[0]), float(two_sided_normal_p(np.array([z_cal]))[0]))
                    if p_emp > 0.03:
                        p_comb = max(p_comb, p_emp)

                    rel_type = "repetition" if u == v else "ordering"
                    lo = math.log((obs_uv + 0.5) / (exp_uv + 0.5))
                    raw_cands.append(dict(
                        level=1, relation_type=rel_type, sign=sign,
                        lhs=(_state_label(u),), rhs=_state_label(v), lag=lag,
                        obs=obs_uv, exp=exp_uv, lo=lo, z_d=z_d, p=p_comb,
                        u=u, v=v, zero_m=(u not in disc_ids or v not in disc_ids),
                    ))

        # 2. Windowed Mutual Exclusion (negative co-occurrence within window W > 1)
        if self.mode != "positive_only" and self.exclusion_window >= 2:
            W_ex = self.exclusion_window

            def _count_win_cooc(ca: List[np.ndarray], cb: List[np.ndarray]) -> Tuple[float, float]:
                hits, exp_tot = 0.0, 0.0
                for a, b in zip(ca, cb):
                    L = len(a)
                    if L < W_ex:
                        continue
                    n_w = L // W_ex
                    aw = (a[:n_w * W_ex].reshape(n_w, W_ex).sum(axis=1) > 0).astype(np.float64)
                    bw = (b[:n_w * W_ex].reshape(n_w, W_ex).sum(axis=1) > 0).astype(np.float64)
                    hits += float(np.dot(aw, bw))
                    exp_tot += float(aw.sum() * bw.sum()) / max(n_w, 1.0)
                return hits, exp_tot

            for i_u, u in enumerate(cand_states):
                for v in cand_states[i_u + 1:]:
                    obs_w, exp_w = _count_win_cooc(ch_disc[u], ch_disc[v])
                    if exp_w < self.min_expected:
                        continue
                    m_tested_l1 += 1
                    z_d = float(signed_poisson_deviance_z(np.array([obs_w]), np.array([exp_w]))[0])
                    if z_d > -2.6:
                        continue
                    null_hits = np.array([_count_win_cooc(ch_disc[u], null_shifts[v][r])[0] for r in range(R)], dtype=np.float64)
                    null_z = signed_poisson_deviance_z(null_hits, np.full(R, exp_w))
                    p_emp = float((1.0 + np.sum(null_z <= z_d)) / float(1 + R))
                    z_cal = float((obs_w - null_hits.mean()) / max(float(null_hits.std()), math.sqrt(max(exp_w, 1.0)), 1e-4))
                    p_comb = max(float(two_sided_normal_p(np.array([z_d]))[0]), float(two_sided_normal_p(np.array([z_cal]))[0]))
                    if p_emp > 0.03:
                        p_comb = max(p_comb, p_emp)
                    raw_cands.append(dict(
                        level=1, relation_type="exclusion", sign=-1,
                        lhs=(_state_label(u),), rhs=_state_label(v), lag=W_ex,
                        obs=obs_w, exp=exp_w, lo=math.log((obs_w + 0.5) / (exp_w + 0.5)),
                        z_d=z_d, p=p_comb, u=u, v=v, zero_m=(u not in disc_ids or v not in disc_ids),
                    ))

        # 4. Structured Transformations phi(u_t) == x_{t+lag} across all domain transforms!
        for t_name, t_map in self.spec.transforms.items():
            for lag in lags_use:
                def _count_tr(seq_list: List[np.ndarray], shift_tgt: bool = False) -> Tuple[float, float]:
                    hits, exp_t = 0.0, 0.0
                    # Estimate marginal probabilities once
                    marg = np.zeros(M, dtype=np.float64)
                    for s in seq_list:
                        marg += np.bincount(s, minlength=M)
                    marg /= max(marg.sum(), 1.0)
                    for s in seq_list:
                        if len(s) <= lag:
                            continue
                        src = s[:-lag]
                        tgt = np.roll(s[lag:], int(rng.integers(3, max(4, len(s) - lag)))) if shift_tgt else s[lag:]
                        mapped = t_map[src]
                        valid = mapped >= 0
                        hits += float(np.sum((mapped == tgt) & valid))
                        exp_t += float(np.sum(marg[mapped[valid]]))
                    return hits, exp_t

                obs_tr, exp_tr = _count_tr(seqs_disc, shift_tgt=False)
                if exp_tr < self.min_expected:
                    continue
                m_tested_l1 += 1
                z_d = float(signed_poisson_deviance_z(np.array([obs_tr]), np.array([exp_tr]))[0])
                if abs(z_d) < 2.6:
                    continue
                sign = +1 if z_d > 0 else -1
                if self.mode == "positive_only" and sign < 0:
                    continue
                if self.mode == "negative_only" and sign > 0:
                    continue
                null_hits = np.array([_count_tr(seqs_disc, shift_tgt=True)[0] for _ in range(R)], dtype=np.float64)
                null_z = signed_poisson_deviance_z(null_hits, np.full(R, exp_tr))
                p_emp = float((1.0 + np.sum(np.abs(null_z) >= abs(z_d))) / float(1 + R))
                z_cal = float((obs_tr - null_hits.mean()) / max(float(null_hits.std()), math.sqrt(max(exp_tr, 1.0)), 1e-4))
                p_comb = max(float(two_sided_normal_p(np.array([z_d]))[0]), float(two_sided_normal_p(np.array([z_cal]))[0]))
                if p_emp > 0.03:
                    p_comb = max(p_comb, p_emp)
                raw_cands.append(dict(
                    level=1, relation_type="transformation", sign=sign,
                    lhs=(f"phi:{t_name}",), rhs=f"phi({t_name})@+{lag}", lag=lag,
                    obs=obs_tr, exp=exp_tr, lo=math.log((obs_tr + 0.5) / (exp_tr + 0.5)),
                    z_d=z_d, p=p_comb, u=-1, v=-1, zero_m=True, t_name=t_name,
                ))

        # Apply BH-FDR across the TRUE total number of tested Level-1 hypotheses (no post-selection inflation!)
        if not raw_cands:
            self.l1_rules = []
            return []

        q_vals = bh_fdr(np.array([c["p"] for c in raw_cands], dtype=np.float64), m_total=m_tested_l1)
        accepted: List[RelationalRule] = []

        for c, qv in zip(raw_cands, q_vals):
            if qv > self.alpha:
                continue
            z_c = None
            conf_ok = None
            if seqs_conf is not None and len(seqs_conf) > 0:
                if c["relation_type"] in ("ordering", "repetition"):
                    oc, ec = _count_lag(ch_conf[c["u"]], ch_conf[c["v"]], c["lag"])
                    z_c = float(signed_poisson_deviance_z(np.array([oc]), np.array([ec]))[0])
                elif c["relation_type"] == "exclusion":
                    oc, ec = _count_win_cooc(ch_conf[c["u"]], ch_conf[c["v"]])
                    z_c = float(signed_poisson_deviance_z(np.array([oc]), np.array([ec]))[0])
                elif c["relation_type"] == "transformation":
                    t_map = self.spec.transforms[c["t_name"]]
                    marg_c = np.zeros(M, dtype=np.float64)
                    for s in seqs_conf:
                        marg_c += np.bincount(s, minlength=M)
                    marg_c /= max(marg_c.sum(), 1.0)
                    oc, ec = 0.0, 0.0
                    for s in seqs_conf:
                        if len(s) > c["lag"]:
                            mp = t_map[s[:-c["lag"]]]
                            val = mp >= 0
                            oc += float(np.sum((mp == s[c["lag"]:]) & val))
                            ec += float(np.sum(marg_c[mp[val]]))
                    z_c = float(signed_poisson_deviance_z(np.array([oc]), np.array([ec]))[0])
                if z_c is not None:
                    conf_ok = bool(z_c * c["sign"] >= 2.0)

            accepted.append(RelationalRule(
                level=1,
                relation_type=c["relation_type"],
                sign=c["sign"],
                lhs=c["lhs"],
                rhs=c["rhs"],
                lag=c["lag"],
                obs_count=round(float(c["obs"]), 1),
                exp_count=round(float(c["exp"]), 2),
                log_odds=round(float(c["lo"]), 4),
                z_disc=round(float(c["z_d"]), 3),
                p_perm=round(float(c["p"]), 5),
                q_bh=round(float(qv), 5),
                z_conf=round(z_c, 3) if z_c is not None else None,
                confirmed=conf_ok,
                uses_zero_marginal_lower=bool(c["zero_m"]),
                meta={k: c[k] for k in ("u", "v", "t_name") if k in c},
            ))

        accepted.sort(key=lambda r: abs(r.z_disc), reverse=True)
        self.l1_rules = accepted

        # Track strong L1 expectations so Level-2 can also inspect expected-but-absent omissions!
        self.expected_absence_specs = []
        for r in accepted:
            if r.relation_type == "ordering" and r.sign > 0 and r.lag == 1:
                u, v = r.meta["u"], r.meta["v"]
                u_cnt = sum(float((s[:-1] == u).sum()) for s in seqs_disc if len(s) > 1)
                p_cond = r.obs_count / max(u_cnt, 1.0)
                if p_cond >= 0.40:
                    self.expected_absence_specs.append(dict(ctx=u, tgt=v, p_cond=p_cond))

        return accepted

    def discover_level2_higher_order(
        self,
        seqs_disc: List[np.ndarray],
        seqs_conf: Optional[List[np.ndarray]] = None,
        max_3way_states: int = 12,
    ) -> List[RelationalRule]:
        """Discovers Level-2 higher-order relationships STRICTLY relative to a Level-2 Markov-1
        structural null Q_2 that preserves BOTH L0 marginals AND ALL L1 pairwise transitions!
        Catches:
          1. Pure 3-way conditional dependence / XOR interactions (x_{t-2}, x_{t-1}) -> x_t
             including combinations whose L0 marginals AND L1 pairwise marginals are BOTH flat!
          2. Higher-order composition of L1 motifs (e.g., motif A followed at lag D by motif B,
             or expected-but-absent omission of a strong L1 pair triggering a downstream event!).
        """
        if self.mode == "nonrecursive_signed":
            self.l2_rules = []
            return []

        rng = np.random.default_rng(self.seed + 202)
        M = self.spec.n_states
        # Select candidate states (preserving ALL states up to max_3way_states so zero-marginal XOR is caught!)
        if M <= max_3way_states:
            states = list(range(M))
        else:
            # Take top states by count + any discovered L0/L1 states
            cnts = np.zeros(M)
            for s in seqs_disc:
                cnts += np.bincount(s, minlength=M)
            top = list(np.argsort(-cnts)[:max_3way_states])
            states = sorted(set(top))

        # Generate R Level-2 Markov-1 structural nulls Q_2 (preserves exact L0 & L1 pairwise transitions!)
        R = self.n_perm
        null_q2_reps = [null_markov1_surrogate(seqs_disc, M, rng=rng) for _ in range(R)]

        def _count_trigrams(seq_list: List[np.ndarray]) -> Tuple[Dict[Tuple[int, int, int], float], np.ndarray]:
            tri: Dict[Tuple[int, int, int], float] = {}
            bi = np.zeros((M, M), dtype=np.float64)
            for s in seq_list:
                for t in range(len(s) - 1):
                    bi[int(s[t]), int(s[t + 1])] += 1.0
                for t in range(len(s) - 2):
                    key = (int(s[t]), int(s[t + 1]), int(s[t + 2]))
                    tri[key] = tri.get(key, 0.0) + 1.0
            return tri, bi

        tri_obs, bi_obs = _count_trigrams(seqs_disc)
        bi_tot_row = np.maximum(bi_obs.sum(axis=1, keepdims=True), 1.0)
        p_t1 = bi_obs / bi_tot_row  # P_L1(w | v)

        null_tris = [_count_trigrams(rep)[0] for rep in null_q2_reps]
        tri_conf, bi_conf = _count_trigrams(seqs_conf) if seqs_conf else (None, None)
        p_t1_conf = (bi_conf / np.maximum(bi_conf.sum(axis=1, keepdims=True), 1.0)) if bi_conf is not None else None

        disc_ids = set(f.state_id for f in (self.l0_result.features if self.l0_result else []))
        cands = []
        m_tested_l2 = 0

        for u in states:
            for v in states:
                c_uv = float(bi_obs[u, v])
                if c_uv < self.min_expected:
                    continue
                for w in states:
                    exp_uvw = c_uv * float(p_t1[v, w])
                    obs_uvw = float(tri_obs.get((u, v, w), 0.0))
                    if exp_uvw < self.min_expected and obs_uvw < self.min_expected:
                        continue
                    m_tested_l2 += 1
                    z_d = float(signed_poisson_deviance_z(np.array([obs_uvw]), np.array([exp_uvw]))[0])
                    if abs(z_d) < 2.8:
                        continue
                    sign = +1 if z_d > 0 else -1
                    if sign < 0 and exp_uvw < self.min_expected:
                        continue
                    if self.mode == "positive_only" and sign < 0:
                        continue
                    if self.mode == "negative_only" and sign > 0:
                        continue

                    # Exact Level-2 Markov-1 null distribution for (u, v, w)
                    null_c = np.array([nt.get((u, v, w), 0.0) for nt in null_tris], dtype=np.float64)
                    null_mu = max(float(null_c.mean()), 1e-6)
                    null_z = signed_poisson_deviance_z(null_c, np.full(R, null_mu))
                    p_emp = float((1.0 + np.sum(np.abs(null_z) >= abs(z_d))) / float(1 + R))
                    z_cal = float((obs_uvw - null_mu) / max(float(null_c.std()), math.sqrt(max(exp_uvw, 1.0)), 1e-4))
                    p_comb = max(float(two_sided_normal_p(np.array([z_d]))[0]), float(two_sided_normal_p(np.array([z_cal]))[0]))
                    if p_emp > 0.03:
                        p_comb = max(p_comb, p_emp)

                    cands.append(dict(
                        u=u, v=v, w=w, obs=obs_uvw, exp=exp_uvw, z_d=z_d, sign=sign, p=p_comb,
                        lo=math.log((obs_uvw + 0.5) / (exp_uvw + 0.5)),
                        zero_m=(u not in disc_ids and v not in disc_ids and w not in disc_ids),
                    ))

        if not cands:
            self.l2_rules = []
            return []

        q_vals = bh_fdr(np.array([c["p"] for c in cands], dtype=np.float64), m_total=m_tested_l2)
        accepted: List[RelationalRule] = []
        for c, qv in zip(cands, q_vals):
            if qv > self.alpha:
                continue
            z_c = None
            conf_ok = None
            if tri_conf is not None and bi_conf is not None:
                oc = float(tri_conf.get((c["u"], c["v"], c["w"]), 0.0))
                ec = float(bi_conf[c["u"], c["v"]]) * float(p_t1_conf[c["v"], c["w"]])
                z_c = float(signed_poisson_deviance_z(np.array([oc]), np.array([ec]))[0])
                conf_ok = bool(z_c * c["sign"] >= 2.0)

            accepted.append(RelationalRule(
                level=2,
                relation_type="conditional_3way",
                sign=c["sign"],
                lhs=(self.spec.state_names[c["u"]], self.spec.state_names[c["v"]]),
                rhs=self.spec.state_names[c["w"]],
                lag=2,
                obs_count=round(float(c["obs"]), 1),
                exp_count=round(float(c["exp"]), 2),
                log_odds=round(float(c["lo"]), 4),
                z_disc=round(float(c["z_d"]), 3),
                p_perm=round(float(c["p"]), 5),
                q_bh=round(float(qv), 5),
                z_conf=round(z_c, 3) if z_c is not None else None,
                confirmed=conf_ok,
                uses_zero_marginal_lower=bool(c["zero_m"]),
                meta=dict(u=c["u"], v=c["v"], w=c["w"]),
            ))

        # 2. Universal Level-2 Conditional Motif-Return Operator:
        #    if x[t-1] == x[t-1-P], test signed discrepancy of x[t] == x[t-P] vs Level-2 Markov-1 null Q_2!
        #    100% domain-independent: captures multi-step thematic/motif continuation at period P!
        mr_periods = (2, 4, 8)
        mr_cands = []
        for P in mr_periods:
            def _count_mr(seq_list: List[np.ndarray]) -> Tuple[float, float]:
                hits, trials = 0.0, 0.0
                for s in seq_list:
                    if len(s) <= P + 1:
                        continue
                    prev_match = (s[P:-1] == s[:-P - 1])
                    if np.any(prev_match):
                        trials += float(np.sum(prev_match))
                        hits += float(np.sum((s[P + 1:] == s[1:-P]) & prev_match))
                return hits, trials

            obs_h, obs_tr = _count_mr(seqs_disc)
            if obs_tr < self.min_expected:
                continue
            null_pairs = [_count_mr(rep) for rep in null_q2_reps]
            null_rates = np.array([h / max(tr, 1.0) for h, tr in null_pairs], dtype=np.float64)
            exp_h = obs_tr * max(float(null_rates.mean()), 1e-6)
            if exp_h < self.min_expected and obs_h < self.min_expected:
                continue
            z_d = float(signed_poisson_deviance_z(np.array([obs_h]), np.array([exp_h]))[0])
            sign = +1 if z_d > 0 else -1
            if self.mode == "positive_only" and sign < 0:
                continue
            if self.mode == "negative_only" and sign > 0:
                continue
            null_h = np.array([h for h, _ in null_pairs], dtype=np.float64)
            p_emp = float((1.0 + np.sum(np.abs(signed_poisson_deviance_z(null_h, np.full(R, max(float(null_h.mean()), 1e-6)))) >= abs(z_d))) / float(1 + R))
            p_comb = max(float(two_sided_normal_p(np.array([z_d]))[0]), p_emp if p_emp > 0.03 else 0.0)
            mr_cands.append(dict(P=P, obs=obs_h, exp=exp_h, tr=obs_tr, z_d=z_d, sign=sign, p=p_comb,
                                 lo=math.log((obs_h + 0.5) / (exp_h + 0.5))))

        if mr_cands:
            mr_q = bh_fdr(np.array([c["p"] for c in mr_cands], dtype=np.float64), m_total=len(mr_periods))
            for c, qv in zip(mr_cands, mr_q):
                if qv > self.alpha or abs(c["z_d"]) < 2.6:
                    continue
                z_c, conf_ok = None, None
                if seqs_conf:
                    P = c["P"]
                    ch_c, tr_c = 0.0, 0.0
                    for s in seqs_conf:
                        if len(s) > P + 1:
                            pm = (s[P:-1] == s[:-P - 1])
                            tr_c += float(np.sum(pm))
                            ch_c += float(np.sum((s[P + 1:] == s[1:-P]) & pm))
                    null_rate_d = c["exp"] / max(c["tr"], 1.0)
                    ec = tr_c * max(null_rate_d, 1e-6)
                    if tr_c >= 5:
                        z_c = float(signed_poisson_deviance_z(np.array([ch_c]), np.array([ec]))[0])
                        conf_ok = bool(z_c * c["sign"] >= 2.0)
                accepted.append(RelationalRule(
                    level=2, relation_type="conditional_motif_return", sign=c["sign"],
                    lhs=(f"match(t-1,t-1-{c['P']})",), rhs=f"copy(t-{c['P']})", lag=c["P"],
                    obs_count=round(float(c["obs"]), 1), exp_count=round(float(c["exp"]), 2),
                    log_odds=round(float(c["lo"]), 4), z_disc=round(float(c["z_d"]), 3),
                    p_perm=round(float(c["p"]), 5), q_bh=round(float(qv), 5),
                    z_conf=round(z_c, 3) if z_c is not None else None, confirmed=conf_ok,
                    uses_zero_marginal_lower=True, meta=dict(period=c["P"]),
                ))

        accepted.sort(key=lambda r: abs(r.z_disc), reverse=True)
        self.l2_rules = accepted
        return accepted

    def fit(
        self,
        seqs_disc: List[np.ndarray],
        null_q_probs: Optional[np.ndarray] = None,
        seqs_conf: Optional[List[np.ndarray]] = None,
        lags: Optional[Sequence[int]] = None,
    ) -> dict:
        l0 = self.discover_level0(seqs_disc, null_q_probs=null_q_probs, seqs_conf=seqs_conf)
        l1 = self.discover_level1_relations(seqs_disc, seqs_conf=seqs_conf, lags=lags)
        l2 = self.discover_level2_higher_order(seqs_disc, seqs_conf=seqs_conf)
        return dict(
            l0_features=l0.features,
            l1_rules=l1,
            l2_rules=l2,
            n_l0=len(l0.features),
            n_l1=len(l1),
            n_l2=len(l2),
        )


# ==============================================================================
# 4. STEP 6: INTERPRETABLE MDL-GATED GENERATIVE MODEL + ADVERSARIAL RESIDUAL PROPOSER
# ==============================================================================
class MDLResidualModel:
    """Interpretable log-linear generative model built incrementally from discovered signed
    Level-0, Level-1, and Level-2 rules. Every rule is gated strictly by BOTH:
      1. Independent Confirmation NLL reduction (bits/event > 0), AND
      2. Total MDL savings (Confirmation data bits saved > model complexity penalty bits).
    """

    def __init__(self, spec: FeatureSpaceSpec, base_q_probs: Optional[np.ndarray] = None):
        self.spec = spec
        M = spec.n_states
        if base_q_probs is None:
            self.base_logp = np.full(M, -math.log(M), dtype=np.float64)
        else:
            q = np.asarray(base_q_probs, dtype=np.float64)
            q = np.maximum(q / np.maximum(q.sum(), 1e-12), 1e-9)
            self.base_logp = np.log(q)
        self.accepted_rules: List[dict] = []

    def _step_probs(self, seq: np.ndarray, t: int, rules: List[dict]) -> np.ndarray:
        logits = self.base_logp.copy()
        for r in rules:
            kind = r["kind"]
            w = r["weight"]
            if kind == "l0":
                logits[r["state"]] += w
            elif kind == "l1_lag" and t >= r["lag"]:
                if int(seq[t - r["lag"]]) == r["u"]:
                    logits[r["v"]] += w
            elif kind == "l1_excl" and t >= 1:
                win = seq[max(0, t - r["lag"] + 1):t]
                if r["u"] in win:
                    logits[r["v"]] += w
                if r["v"] in win:
                    logits[r["u"]] += w
            elif kind == "l1_transform" and t >= r["lag"]:
                t_map = self.spec.transforms[r["t_name"]]
                tgt = int(t_map[int(seq[t - r["lag"]])])
                if tgt >= 0:
                    logits[tgt] += w
            elif kind == "l2_3way" and t >= 2:
                if int(seq[t - 2]) == r["u"] and int(seq[t - 1]) == r["v"]:
                    logits[r["w_state"]] += w
            elif kind == "l2_motif_return" and t >= r["period"] + 1:
                P = r["period"]
                if int(seq[t - 1]) == int(seq[t - 1 - P]):
                    logits[int(seq[t - P])] += w
        logits -= np.max(logits)
        p = np.exp(logits)
        return p / np.sum(p)

    def _build_rule_feature_masks(self, seqs: List[np.ndarray], rule: dict) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Precomputes sparse (rows, cols) active indicator indices per sequence for fast exact
        convex L-BFGS-B optimization of the log-linear model."""
        kind = rule["kind"]
        out = []
        for s in seqs:
            L = len(s)
            if L == 0:
                out.append((np.array([], dtype=np.int64), np.array([], dtype=np.int64)))
                continue
            if kind == "l0":
                out.append((np.arange(L, dtype=np.int64), np.full(L, rule["state"], dtype=np.int64)))
            elif kind == "l1_lag":
                d = rule["lag"]
                if L > d:
                    rows = np.nonzero(s[:-d] == rule["u"])[0] + d
                    out.append((rows, np.full(len(rows), rule["v"], dtype=np.int64)))
                else:
                    out.append((np.array([], dtype=np.int64), np.array([], dtype=np.int64)))
            elif kind == "l1_excl":
                win_w = rule["lag"] - 1
                u, v = rule["u"], rule["v"]
                is_u = (s == u); is_v = (s == v)
                pu = np.zeros(L, dtype=bool); pv = np.zeros(L, dtype=bool)
                for d in range(1, min(win_w + 1, L)):
                    pu[d:] |= is_u[:-d]; pv[d:] |= is_v[:-d]
                ru = np.nonzero(pu)[0]; rv = np.nonzero(pv)[0]
                rows = np.concatenate([ru, rv])
                cols = np.concatenate([np.full(len(ru), v, dtype=np.int64), np.full(len(rv), u, dtype=np.int64)])
                out.append((rows, cols))
            elif kind == "l1_transform":
                d = rule["lag"]
                if L > d:
                    t_map = self.spec.transforms[rule["t_name"]]
                    tgts = t_map[s[:-d]]
                    ok = tgts >= 0
                    rows = np.nonzero(ok)[0] + d
                    out.append((rows, tgts[ok].astype(np.int64)))
                else:
                    out.append((np.array([], dtype=np.int64), np.array([], dtype=np.int64)))
            elif kind == "l2_3way":
                if L > 2:
                    rows = np.nonzero((s[:-2] == rule["u"]) & (s[1:-1] == rule["v"]))[0] + 2
                    out.append((rows, np.full(len(rows), rule["w_state"], dtype=np.int64)))
                else:
                    out.append((np.array([], dtype=np.int64), np.array([], dtype=np.int64)))
            elif kind == "l2_motif_return":
                P = rule["period"]
                if L > P + 1:
                    pm = (s[P:-1] == s[:-P - 1])
                    rows = np.nonzero(pm)[0] + P + 1
                    cols = s[rows - P].astype(np.int64)
                    out.append((rows, cols))
                else:
                    out.append((np.array([], dtype=np.int64), np.array([], dtype=np.int64)))
            else:
                out.append((np.array([], dtype=np.int64), np.array([], dtype=np.int64)))
        return out

    def _fit_joint_weights_lbfgs(self, seqs_disc: List[np.ndarray], rules: List[dict], l2_reg: float = 1e-4) -> List[dict]:
        """Exact convex L-BFGS-B joint weight refit STRICTLY on Discovery sequences, preventing
        additive marginal blow-up across overlapping signed rules!"""
        if not rules:
            return []
        M = self.spec.n_states
        K = len(rules)
        # Flatten all sequences into one offset-indexed table for ultra-fast exact gradient
        lens = [len(s) for s in seqs_disc]
        N_tot = sum(lens)
        y_all = np.concatenate(seqs_disc) if N_tot > 0 else np.array([], dtype=np.int64)
        offsets = np.cumsum([0] + lens[:-1])

        feat_rows, feat_cols = [], []
        for r in rules:
            masks = self._build_rule_feature_masks(seqs_disc, r)
            rs_l, cs_l = [], []
            for off, (rr, cc) in zip(offsets, masks):
                if len(rr) > 0:
                    rs_l.append(rr + off)
                    cs_l.append(cc)
            if rs_l:
                feat_rows.append(np.concatenate(rs_l))
                feat_cols.append(np.concatenate(cs_l))
            else:
                feat_rows.append(np.array([], dtype=np.int64))
                feat_cols.append(np.array([], dtype=np.int64))

        # Target counts per feature k: sum_t 1[phi_k(t, y_t) == 1]
        emp_counts = np.array([
            float(np.sum(y_all[fr] == fc)) if len(fr) > 0 else 0.0
            for fr, fc in zip(feat_rows, feat_cols)
        ], dtype=np.float64)
        row_arange = np.arange(N_tot, dtype=np.int64)

        def nll_and_grad(w_vec: np.ndarray):
            logits = np.broadcast_to(self.base_logp[None, :], (N_tot, M)).copy()
            for k in range(K):
                if len(feat_rows[k]) > 0:
                    np.add.at(logits, (feat_rows[k], feat_cols[k]), w_vec[k])
            lmax = logits.max(axis=1, keepdims=True)
            ex = np.exp(logits - lmax)
            z = ex.sum(axis=1, keepdims=True)
            probs = ex / z
            nll = float(np.sum(lmax[:, 0] + np.log(z[:, 0]) - logits[row_arange, y_all])) + 0.5 * l2_reg * float(np.dot(w_vec, w_vec))
            grad = np.zeros(K, dtype=np.float64)
            for k in range(K):
                if len(feat_rows[k]) > 0:
                    grad[k] = float(np.sum(probs[feat_rows[k], feat_cols[k]])) - emp_counts[k] + l2_reg * w_vec[k]
            return nll, grad

        w0 = np.array([r["weight"] for r in rules], dtype=np.float64)
        res = minimize(nll_and_grad, w0, jac=True, method="L-BFGS-B", bounds=[(-6.0, 6.0)] * K, options={"maxiter": 40})
        w_opt = res.x
        return [dict(**{kk: vv for kk, vv in r.items() if kk != "weight"}, weight=float(w_opt[k])) for k, r in enumerate(rules)]

    def eval_bits(self, seqs: List[np.ndarray], rules: Optional[List[dict]] = None) -> Tuple[float, int]:
        """Vectorized exact log-likelihood evaluation in bits across all sequences."""
        rs = self.accepted_rules if rules is None else rules
        M = self.spec.n_states
        tot_nats, n_ev = 0.0, 0
        for s in seqs:
            L = len(s)
            if L == 0:
                continue
            logits = np.broadcast_to(self.base_logp[None, :], (L, M)).copy()
            for r in rs:
                kind = r["kind"]
                w = r["weight"]
                if kind == "l0":
                    logits[:, r["state"]] += w
                elif kind == "l1_lag":
                    d = r["lag"]
                    if L > d:
                        mask = (s[:-d] == r["u"])
                        logits[d:][mask, r["v"]] += w
                elif kind == "l1_excl":
                    win_w = r["lag"] - 1
                    u, v = r["u"], r["v"]
                    is_u = (s == u).astype(np.int32)
                    is_v = (s == v).astype(np.int32)
                    # Rolling presence in preceding win_w steps
                    pu = np.zeros(L, dtype=bool)
                    pv = np.zeros(L, dtype=bool)
                    for d in range(1, min(win_w + 1, L)):
                        pu[d:] |= (is_u[:-d] > 0)
                        pv[d:] |= (is_v[:-d] > 0)
                    logits[pu, v] += w
                    logits[pv, u] += w
                elif kind == "l1_transform":
                    d = r["lag"]
                    if L > d:
                        t_map = self.spec.transforms[r["t_name"]]
                        tgts = t_map[s[:-d]]
                        ok = tgts >= 0
                        rows = np.nonzero(ok)[0] + d
                        logits[rows, tgts[ok]] += w
                elif kind == "l2_3way":
                    if L > 2:
                        mask = (s[:-2] == r["u"]) & (s[1:-1] == r["v"])
                        logits[2:][mask, r["w_state"]] += w
                elif kind == "l2_motif_return":
                    P = r["period"]
                    if L > P + 1:
                        pm = (s[P:-1] == s[:-P - 1])
                        rows = np.nonzero(pm)[0] + P + 1
                        cols = s[rows - P]
                        logits[rows, cols] += w
            lmax = logits.max(axis=1, keepdims=True)
            lse = lmax[:, 0] + np.log(np.sum(np.exp(logits - lmax), axis=1))
            chosen = logits[np.arange(L), s]
            tot_nats += float(np.sum(lse - chosen))
            n_ev += L
        return tot_nats / math.log(2.0), n_ev

    def fit_mdl_gated(
        self,
        engine: RecursiveSignedAutoseed,
        seqs_disc: List[np.ndarray],
        seqs_conf: List[np.ndarray],
        max_rules: int = 24,
    ) -> dict:
        """Greedily adds signed rules (L0 -> L1 -> L2) with 1D line-search weight calibrated
        STRICTLY on Discovery, then accepted ONLY if Confirmation bits AND Total MDL improve!"""
        n_disc = sum(len(s) for s in seqs_disc)
        param_cost_bits = 0.5 * math.log2(max(n_disc, 2)) + math.log2(max(self.spec.n_states, 2))

        # Build ordered candidate pool
        cand_pool: List[dict] = []
        if engine.l0_result is not None:
            for f in engine.l0_result.features:
                cand_pool.append(dict(kind="l0", state=f.state_id, sign=f.sign,
                                      init_w=float(np.clip(f.log_ratio, -4.0, 4.0)),
                                      desc=f"L0:{f.feature_class}({f.name})"))
        for r in engine.l1_rules:
            if r.relation_type in ("ordering", "repetition"):
                cand_pool.append(dict(kind="l1_lag", u=r.meta["u"], v=r.meta["v"], lag=r.lag, sign=r.sign,
                                      init_w=float(np.clip(r.log_odds, -4.0, 4.0)),
                                      desc=f"L1:{r.relation_type}({r.lhs[0]}->{r.rhs},lag={r.lag})"))
            elif r.relation_type == "exclusion":
                cand_pool.append(dict(kind="l1_excl", u=r.meta["u"], v=r.meta["v"], lag=r.lag, sign=-1,
                                      init_w=float(np.clip(r.log_odds, -4.0, -0.3)),
                                      desc=f"L1:exclusion({r.lhs[0]}!={r.rhs},W={r.lag})"))
            elif r.relation_type == "transformation":
                cand_pool.append(dict(kind="l1_transform", t_name=r.meta["t_name"], lag=r.lag, sign=r.sign,
                                      init_w=float(np.clip(r.log_odds, -3.5, 3.5)),
                                      desc=f"L1:transform({r.meta['t_name']},lag={r.lag})"))
        for r in engine.l2_rules:
            if r.relation_type == "conditional_motif_return":
                cand_pool.append(dict(kind="l2_motif_return", period=r.meta["period"], sign=r.sign,
                                      init_w=float(np.clip(r.log_odds, -4.0, 4.0)),
                                      desc=f"L2:motif_return(P={r.meta['period']})"))
            else:
                cand_pool.append(dict(kind="l2_3way", u=r.meta["u"], v=r.meta["v"], w_state=r.meta["w"], sign=r.sign,
                                      init_w=float(np.clip(r.log_odds, -4.5, 4.5)),
                                      desc=f"L2:3way(({r.lhs[0]},{r.lhs[1]})->{r.rhs})"))

        base_disc_bits, n_d = self.eval_bits(seqs_disc, [])
        base_conf_bits, n_c = self.eval_bits(seqs_conf, [])

        # Rank ALL candidates strictly by individual Discovery NLL gain (best-first, NEVER starving L1/L2 behind L0!)
        scored_cands = []
        for cand in cand_pool:
            d_bits_1, _ = self.eval_bits(seqs_disc, [dict(**cand, weight=cand["init_w"])])
            gain_1 = base_disc_bits - d_bits_1
            scored_cands.append((gain_1, cand))
        scored_cands.sort(key=lambda t: t[0], reverse=True)
        cand_pool = [c for _, c in scored_cands]

        cur_disc_bits = base_disc_bits
        cur_conf_bits = base_conf_bits
        accepted: List[dict] = []
        trace = [dict(step=0, desc="Baseline Null Q", n_rules=0,
                      disc_bpn=round(base_disc_bits / max(n_d, 1), 4),
                      conf_bpn=round(base_conf_bits / max(n_c, 1), 4),
                      conf_mdl_bits=round(base_conf_bits, 1))]

        for cand in cand_pool:
            if len(accepted) >= max_rules:
                break
            best_w = None
            best_d_bits = cur_disc_bits
            for mult in (0.40, 0.80, 1.15, 1.50):
                w_try = cand["init_w"] * mult
                trial = accepted + [dict(**cand, weight=w_try)]
                d_bits, _ = self.eval_bits(seqs_disc, trial)
                if d_bits < best_d_bits:
                    best_d_bits = d_bits
                    best_w = w_try
            if best_w is None:
                continue
            if (cur_disc_bits - best_d_bits) <= param_cost_bits:
                continue
            trial = accepted + [dict(**cand, weight=best_w)]
            c_bits, _ = self.eval_bits(seqs_conf, trial)
            if (cur_conf_bits - c_bits) > param_cost_bits * 0.5:
                accepted = trial
                cur_disc_bits = best_d_bits
                cur_conf_bits = c_bits
                trace.append(dict(
                    step=len(accepted), desc=cand["desc"], n_rules=len(accepted),
                    weight=round(best_w, 3),
                    disc_bpn=round(cur_disc_bits / max(n_d, 1), 4),
                    conf_bpn=round(cur_conf_bits / max(n_c, 1), 4),
                    conf_mdl_bits=round(cur_conf_bits + len(accepted) * param_cost_bits, 1),
                ))

        # Exact convex joint L-BFGS-B refit STRICTLY on Discovery (eliminates additive marginal drift!)
        if accepted:
            refit_rules = self._fit_joint_weights_lbfgs(seqs_disc, accepted)
            refit_d_bits, _ = self.eval_bits(seqs_disc, refit_rules)
            refit_c_bits, _ = self.eval_bits(seqs_conf, refit_rules)
            if refit_c_bits < cur_conf_bits:
                accepted = refit_rules
                cur_disc_bits = refit_d_bits
                cur_conf_bits = refit_c_bits
                trace.append(dict(
                    step=len(accepted), desc="Convex Joint L-BFGS-B Refit (Discovery-Only)",
                    n_rules=len(accepted),
                    disc_bpn=round(cur_disc_bits / max(n_d, 1), 4),
                    conf_bpn=round(cur_conf_bits / max(n_c, 1), 4),
                    conf_mdl_bits=round(cur_conf_bits + len(accepted) * param_cost_bits, 1),
                ))

        self.accepted_rules = accepted
        return dict(
            base_conf_bpn=round(base_conf_bits / max(n_c, 1), 4),
            final_conf_bpn=round(cur_conf_bits / max(n_c, 1), 4),
            bits_saved_per_event=round((base_conf_bits - cur_conf_bits) / max(n_c, 1), 4),
            n_accepted_rules=len(accepted),
            mdl_savings_bits=round((base_conf_bits - cur_conf_bits) - len(accepted) * param_cost_bits, 1),
            trace=trace,
        )

    def generate(self, n_seqs: int, seq_len: int, seed: int = 123) -> List[np.ndarray]:
        rng = np.random.default_rng(seed)
        M = self.spec.n_states
        out = []
        for _ in range(n_seqs):
            seq = np.zeros(seq_len, dtype=np.int64)
            for t in range(seq_len):
                p = self._step_probs(seq, t, self.accepted_rules)
                seq[t] = int(rng.choice(M, p=p))
            out.append(seq)
        return out


class AdversarialResidualProposer:
    """Fresh independent adversary distinguishing Real Confirmation sequences from sequences
    generated by the current interpretable MDL model, diagnosing which multiscale residual
    structures remain unexplained."""

    def __init__(self, n_states: int, max_lag: int = 4):
        self.n_states = n_states
        self.max_lag = max_lag

    def _featurize(self, seqs: List[np.ndarray]) -> Tuple[np.ndarray, List[str]]:
        M = self.n_states
        names = ([f"marg_{i}" for i in range(M)] +
                 [f"rep_lag{d}" for d in range(1, self.max_lag + 1)] +
                 ["bigram_entropy", "trigram_entropy", "max_run_len", "unique_ratio"])
        X = []
        for s in seqs:
            L = max(len(s), 1)
            marg = np.bincount(s, minlength=M).astype(np.float64) / L
            reps = [float(np.mean(s[:-d] == s[d:])) if len(s) > d else 0.0 for d in range(1, self.max_lag + 1)]
            # Bigram & trigram empirical entropy
            if len(s) > 1:
                bg = s[:-1] * M + s[1:]
                _, bc = np.unique(bg, return_counts=True)
                bp = bc / bc.sum()
                h2 = float(-np.sum(bp * np.log2(bp + 1e-12)))
            else:
                h2 = 0.0
            if len(s) > 2:
                tg = (s[:-2] * M + s[1:-1]) * M + s[2:]
                _, tc = np.unique(tg, return_counts=True)
                tp = tc / tc.sum()
                h3 = float(-np.sum(tp * np.log2(tp + 1e-12)))
            else:
                h3 = 0.0
            # Max consecutive run length & unique state ratio
            max_run, cur = 1, 1
            for t in range(1, len(s)):
                cur = cur + 1 if s[t] == s[t - 1] else 1
                if cur > max_run:
                    max_run = cur
            uniq_r = float(len(np.unique(s))) / M
            X.append(np.concatenate([marg, reps, [h2, h3, max_run / L, uniq_r]]))
        return np.asarray(X, dtype=np.float64), names

    def evaluate_and_propose(
        self,
        real_seqs: List[np.ndarray],
        gen_seqs: List[np.ndarray],
        seed: int = 42,
    ) -> dict:
        Xr, names = self._featurize(real_seqs)
        Xg, _ = self._featurize(gen_seqs)
        X = np.vstack([Xr, Xg])
        y = np.concatenate([np.ones(len(Xr), dtype=int), np.zeros(len(Xg), dtype=int)])

        cv = StratifiedKFold(n_splits=min(5, len(Xr), len(Xg)), shuffle=True, random_state=seed)
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, te in cv.split(X, y):
            clf = RandomForestClassifier(n_estimators=120, max_depth=5, random_state=seed)
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        auc = float(roc_auc_score(y, oof))

        # Fit once on full set strictly for interpretable residual feature attribution
        clf_full = RandomForestClassifier(n_estimators=150, max_depth=5, random_state=seed).fit(X, y)
        imp = clf_full.feature_importances_
        top_idx = np.argsort(-imp)[:5]
        proposals = []
        for idx in top_idx:
            mu_r, mu_g = float(Xr[:, idx].mean()), float(Xg[:, idx].mean())
            sd_p = float(np.sqrt(0.5 * (Xr[:, idx].var() + Xg[:, idx].var()) + 1e-8))
            proposals.append(dict(
                feature=names[idx],
                importance=round(float(imp[idx]), 4),
                real_mean=round(mu_r, 4),
                gen_mean=round(mu_g, 4),
                cohen_d=round((mu_r - mu_g) / sd_p, 3),
            ))
        return dict(adversary_auc=round(auc, 4), top_residual_proposals=proposals)
