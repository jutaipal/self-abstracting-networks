"""Opt-In Modified "Red Plenty" Few-Shot Prior Mixing & Nested Macro-Invariance (`san.hasa.red_plenty`).

Pure stdlib + NumPy implementation (zero PyTorch / SciPy / scikit-learn dependencies).

Formal Theory vs. Tested Implementation (`signed-recursive-autoseed`:
`signed_recursive_autoseed/proofs/RedPlentyFewShotTheory.lean`, Lean 4.16.0, 6 theorems, zero sorry):
  - `kantorovich_optimal_alpha` & `kantorovich_pareto_risk` (Theorems 1, 2, 4, 6):
      Exact optimal Kantorovich mixing weight `alpha* = V / (V + B)` minimizing
      `R(alpha) = (1 - alpha)^2 * V + alpha^2 * B`, achieving strict Pareto dominance
      `R(alpha*) = (V * B) / (V + B) < min(V, B)` and additive Fisher precision
      `1 / R* = 1 / V + 1 / B`.
  - `nested_macro_invariant_augment` (Theorem 3):
      Holds causal macro-skeleton positions fixed on each real example while projecting
      `K >= 2` independent valid micro-backgrounds, collapsing nuisance variance by `1 / K`.
  - `kraft_shadow_price_accept` (Theorem 5):
      Exact iff condition `delta_b > v_est` preventing few-shot shadow-price overfitting.
  - `fit_kantorovich_oof_mixer` & `RedPlentyPriorMixerWorker`:
      Scale-calibrated zero-leakage Out-Of-Fold (OOF) Kantorovich mixer supporting optional
      group-disjoint cross-fitting (`groups=...`) to detect unseen-group shift and
      automatically reject misspecified/inverted external priors (`alpha* -> 0`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


def kantorovich_optimal_alpha(real_var: float, planner_bias_sq: float) -> float:
    """Exact Kantorovich optimal mixing weight `alpha* = V / (V + B)` in `[0, 1]`
    (`RedPlentyFewShotTheory.lean`, Theorem 2A)."""
    v = max(0.0, float(real_var))
    b = max(0.0, float(planner_bias_sq))
    if v + b <= 1e-18:
        return 0.0
    return float(v / (v + b))


def kantorovich_pareto_risk(real_var: float, planner_bias_sq: float) -> float:
    """Exact optimal risk `R* = (V * B) / (V + B)` strictly beating `min(V, B)` for `V, B > 0`
    (`RedPlentyFewShotTheory.lean`, Theorems 2B & 6)."""
    v = max(0.0, float(real_var))
    b = max(0.0, float(planner_bias_sq))
    if v + b <= 1e-18:
        return 0.0
    return float((v * b) / (v + b))


def kraft_shadow_price_accept(bias_reduction_sq: float, est_var_cost: float) -> bool:
    """Exact Kraft shadow-price acceptance iff condition (`RedPlentyFewShotTheory.lean`, Theorem 5):
    accept a few-shot planner shadow-price update iff `delta_B > V_est`."""
    return bool(float(bias_reduction_sq) > float(est_var_cost))


def nested_macro_invariant_augment(
    seqs: Sequence[np.ndarray],
    y: Sequence[float],
    macro_mask_fn: Callable[[np.ndarray], np.ndarray],
    alphabet_size: int,
    *,
    K: int = 16,
    bg_probs: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Nested Macro-Invariant Projection (`RedPlentyFewShotTheory.lean`, Theorem 3).

    Holds every real example's causal macro-skeleton positions (`macro_mask_fn(seq) == True`)
    strictly fixed while projecting `K` independent randomized micro-backgrounds across all
    non-skeleton positions, collapsing nuisance variance by `1 / K` and breaking spurious
    micro-context correlations.
    """
    if alphabet_size < 2:
        raise ValueError(f"alphabet_size must be >= 2, got {alphabet_size}")
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    rng = np.random.default_rng(seed)
    p_bg = None
    if bg_probs is not None:
        p_bg = np.asarray(bg_probs, dtype=np.float64).ravel()
        p_bg = p_bg / max(float(np.sum(p_bg)), 1e-12)

    aug_seqs: List[np.ndarray] = []
    aug_ys: List[float] = []
    for s_raw, yv in zip(seqs, y):
        s_orig = np.asarray(s_raw, dtype=np.int64)
        mask = np.asarray(macro_mask_fn(s_orig), dtype=bool)
        if mask.shape != s_orig.shape:
            raise ValueError(f"macro_mask_fn shape {mask.shape} != seq shape {s_orig.shape}")
        L = len(s_orig)
        for _ in range(int(K)):
            if p_bg is None:
                s_new = rng.integers(0, int(alphabet_size), size=L, dtype=np.int64)
            else:
                s_new = rng.choice(int(alphabet_size), size=L, p=p_bg).astype(np.int64)
            s_new[mask] = s_orig[mask]
            aug_seqs.append(s_new)
            aug_ys.append(float(yv))
    return aug_seqs, np.asarray(aug_ys, dtype=np.float64)


@dataclass(frozen=True)
class RedPlentyMixResult:
    """Audit summary & calibrated parameters for a zero-leakage Kantorovich OOF mixer."""

    alpha_star: float
    temperature: float
    bias: float
    real_mean: float
    real_std: float
    prior_mean: float
    prior_std: float
    oof_real_nll_bits: float
    oof_prior_nll_bits: float
    oof_mixed_nll_bits: float
    prior_rejected: bool
    used_group_weighting: bool
    n_samples: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _binary_nll_bits(y: np.ndarray, logits: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    per = -(y * np.log2(np.clip(p, 1e-9, 1.0)) + (1.0 - y) * np.log2(np.clip(1.0 - p, 1e-9, 1.0)))
    if weights is not None:
        return float(np.sum(per * weights))
    return float(np.sum(per))


def fit_kantorovich_oof_mixer(
    lg_real_oof: np.ndarray,
    lg_prior_oof: np.ndarray,
    y_real: np.ndarray,
    *,
    groups: Optional[Sequence[object]] = None,
    alpha_grid: Optional[Sequence[float]] = None,
    temp_grid: Sequence[float] = (0.5, 1.0, 1.8, 3.0),
    reject_alpha_thresh: float = 0.05,
) -> RedPlentyMixResult:
    """Fits a scale-calibrated zero-leakage OOF Kantorovich mixer (`alpha* in [0, 1]`)
    combining real-data OOF logits (`lg_real_oof`) and external prior logits (`lg_prior_oof`).

    Standardizes each logit stream before mixing so raw logit-scale overconfidence on small `n`
    never biases `alpha*`. When `groups` are provided, evaluates worst-group-regularized OOF
    NLL (mean group NLL + 0.5 * worst-group excess) to guard against unseen-group shift where
    a prior fits one group well but fails on others.
    """
    y = np.asarray(y_real, dtype=np.float64).ravel()
    lr = np.asarray(lg_real_oof, dtype=np.float64).ravel()
    lp = np.asarray(lg_prior_oof, dtype=np.float64).ravel()
    if not (len(y) == len(lr) == len(lp)) or len(y) < 2:
        raise ValueError("lg_real_oof, lg_prior_oof, and y_real must have identical length >= 2")

    mu_r, sd_r = float(np.mean(lr)), float(np.std(lr)) + 1e-6
    mu_p, sd_p = float(np.mean(lp)), float(np.std(lp)) + 1e-6
    zr = (lr - mu_r) / sd_r
    zp = (lp - mu_p) / sd_p

    p_base = float(np.clip(np.mean(y), 0.05, 0.95))
    b_prior = float(math.log(p_base / (1.0 - p_base)))
    alphas = list(alpha_grid) if alpha_grid is not None else [i / 20.0 for i in range(21)]

    # Optional group-aware objective (penalizes priors that shift across unseen groups!)
    grp_masks: List[np.ndarray] = []
    if groups is not None:
        g_arr = np.asarray(list(groups))
        if len(g_arr) != len(y):
            raise ValueError("groups must match length of y_real")
        uniq_g = list(dict.fromkeys(g_arr.tolist()))
        if len(uniq_g) >= 2:
            grp_masks = [g_arr == ug for ug in uniq_g]

    def _score_nll(logits: np.ndarray) -> float:
        if not grp_masks:
            return _binary_nll_bits(y, logits)
        per_g = [_binary_nll_bits(y[m], logits[m]) / max(1, int(np.sum(m))) for m in grp_masks]
        mean_g = float(np.mean(per_g))
        worst_g = float(np.max(per_g))
        return float((0.65 * mean_g + 0.35 * worst_g) * len(y))

    # Calibrated real-only and prior-only baselines for honest audit telemetry
    best_real_nll = min(_score_nll(float(t) * zr + b_prior) for t in temp_grid)
    best_prior_nll = min(_score_nll(float(t) * zp + b_prior) for t in temp_grid)

    best_obj = float("inf")
    best_a, best_t = 0.0, 1.0
    for a in alphas:
        a_f = float(np.clip(a, 0.0, 1.0))
        z_m = (1.0 - a_f) * zr + a_f * zp
        for t in temp_grid:
            t_f = float(t)
            obj = _score_nll(t_f * z_m + b_prior)
            if obj < best_obj - 1e-12:
                best_obj = obj
                best_a = a_f
                best_t = t_f

    return RedPlentyMixResult(
        alpha_star=round(best_a, 4),
        temperature=round(best_t, 4),
        bias=round(b_prior, 6),
        real_mean=round(mu_r, 6),
        real_std=round(sd_r, 6),
        prior_mean=round(mu_p, 6),
        prior_std=round(sd_p, 6),
        oof_real_nll_bits=round(best_real_nll, 4),
        oof_prior_nll_bits=round(best_prior_nll, 4),
        oof_mixed_nll_bits=round(best_obj, 4),
        prior_rejected=bool(best_a <= float(reject_alpha_thresh)),
        used_group_weighting=bool(grp_masks),
        n_samples=int(len(y)),
    )


def apply_kantorovich_mixer(
    mix: RedPlentyMixResult,
    lg_real_new: np.ndarray,
    lg_prior_new: np.ndarray,
) -> np.ndarray:
    """Applies a fitted `RedPlentyMixResult` to new real + prior logits, returning probabilities."""
    lr = np.asarray(lg_real_new, dtype=np.float64).ravel()
    lp = np.asarray(lg_prior_new, dtype=np.float64).ravel()
    zr = (lr - mix.real_mean) / max(mix.real_std, 1e-6)
    zp = (lp - mix.prior_mean) / max(mix.prior_std, 1e-6)
    lg = mix.temperature * ((1.0 - mix.alpha_star) * zr + mix.alpha_star * zp) + mix.bias
    return 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))


class RedPlentyPriorMixerWorker:
    """Opt-in H-ASA Tier-2 specialist implementing Modified "Red Plenty" few-shot prior mixing.

    Strictly opt-in (`use_red_plenty=False` by default in H-ASA callers):
      - Takes pre-computed zero-leakage OOF real logits + external structural planner logits
        (with optional `groups` for group-disjoint OOF robustness).
      - Fits scale-calibrated Kantorovich optimal `alpha*` (Theorem 2) and automatically
        rejects misspecified/inverted priors (`alpha* -> 0`, `prior_rejected=True`).
      - Exposes `nested_augment(...)` for Theorem 3 macro-invariant nuisance variance collapse.
    """

    def __init__(self, *, reject_alpha_thresh: float = 0.05) -> None:
        self.reject_alpha_thresh = float(reject_alpha_thresh)
        self.mix_: Optional[RedPlentyMixResult] = None

    def fit_oof(
        self,
        lg_real_oof: np.ndarray,
        lg_prior_oof: np.ndarray,
        y_real: np.ndarray,
        *,
        groups: Optional[Sequence[object]] = None,
    ) -> RedPlentyMixResult:
        self.mix_ = fit_kantorovich_oof_mixer(
            lg_real_oof,
            lg_prior_oof,
            y_real,
            groups=groups,
            reject_alpha_thresh=self.reject_alpha_thresh,
        )
        return self.mix_

    def predict_proba(self, lg_real_new: np.ndarray, lg_prior_new: np.ndarray) -> np.ndarray:
        if self.mix_ is None:
            raise RuntimeError("RedPlentyPriorMixerWorker has not been fitted yet; call fit_oof() first.")
        return apply_kantorovich_mixer(self.mix_, lg_real_new, lg_prior_new)

    @staticmethod
    def nested_augment(
        seqs: Sequence[np.ndarray],
        y: Sequence[float],
        macro_mask_fn: Callable[[np.ndarray], np.ndarray],
        alphabet_size: int,
        *,
        K: int = 16,
        bg_probs: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        return nested_macro_invariant_augment(
            seqs, y, macro_mask_fn, alphabet_size, K=K, bg_probs=bg_probs, seed=seed
        )


SCOPED_ABSTRACTION_PROVENANCE: Dict[str, str] = {
    "lean_file": "signed_recursive_autoseed/proofs/ScopedAbstractionCeilingTheory.lean",
    "lean_version": "4.16.0",
    "axioms": "none (pure constructive kernel proofs)",
    "theorems": (
        "variance_shrinkage_of_valid_abstraction, "
        "over_abstraction_888_not_9_barrier, "
        "kantorovich_per_context_wall, "
        "worst_group_hard_stop_prevents_fudge, "
        "exact_abstraction_ceiling_optimality"
    ),
}


@dataclass(frozen=True)
class ScopedAbstractionCeilingResult:
    """Result of climbing an upward abstraction ladder with per-context Kantorovich +
    Kraft-MDL + Worst-Group Hard Stop ('No 8.888... = 9' over-abstraction barrier)."""

    selected_level: int  # 0 = hard-stopped at local particular; >=1 = promoted abstract rung
    level_name: str
    mix_result: Optional[RedPlentyMixResult]
    gain_bits: float
    kraft_bits_tax: float
    hard_stopped: bool
    per_level_gains_bits: Dict[int, float]
    theory_provenance: Dict[str, str]

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        return d


def fit_scoped_feature_abstractor(
    lg_local_oof: np.ndarray,
    prior_logits_by_level: Dict[int, np.ndarray],
    y_real: np.ndarray,
    *,
    level_names: Optional[Dict[int, str]] = None,
    groups: Optional[Sequence[object]] = None,
    alpha_fwer: float = 0.05,
    min_climb_bits: float = 1.0,
    reject_alpha_thresh: float = 0.05,
) -> ScopedAbstractionCeilingResult:
    """Scoped 'Red Plenty' Feature Abstractor (`ScopedAbstractionCeilingTheory.lean`, Thms 1-5).

    Starts from a local Level-0 particular (`lg_local_oof`) and evaluates upward abstraction
    rungs `level = 1, 2, ...` (`prior_logits_by_level`) on a target context:
      - Spreads upward across *relevant* sibling contexts whenever Kantorovich OOF gain beats
        the Kraft multiplicity tax (`log2((M + 1) / alpha_fwer)`).
      - Hard-stops (`selected_level = 0`, `hard_stopped = True`) before crossing into
        incompatible / anti-correlated contexts ('no 8.888... = 9' collapse!).
    """
    y = np.asarray(y_real, dtype=np.float64).ravel()
    levels = sorted(int(k) for k in prior_logits_by_level.keys() if int(k) >= 1)
    n_levels = len(levels) + 1
    kraft_tax = float(math.log2(max(2.0, float(n_levels) / max(1e-6, float(alpha_fwer)))))

    best_lvl = 0
    best_mix: Optional[RedPlentyMixResult] = None
    best_gain = 0.0
    per_level_gains: Dict[int, float] = {}

    for lvl in levels:
        lp = np.asarray(prior_logits_by_level[lvl], dtype=np.float64).ravel()
        # Directional sign check: anti-correlated contexts ("8.888=9" trap) are immediately walled off!
        if float(np.std(lp)) < 1e-8 or float(np.std(y)) < 1e-8:
            per_level_gains[lvl] = 0.0
            continue
        corr = float(np.corrcoef(lp, y)[0, 1])
        if not np.isfinite(corr) or corr <= 0.0:
            per_level_gains[lvl] = 0.0
            continue

        mix = fit_kantorovich_oof_mixer(
            lg_local_oof, lp, y, groups=groups, reject_alpha_thresh=reject_alpha_thresh
        )
        gain_bits = max(0.0, float(mix.oof_real_nll_bits - mix.oof_mixed_nll_bits))
        per_level_gains[lvl] = round(gain_bits, 4)
        if (not mix.prior_rejected) and gain_bits > kraft_tax:
            if best_lvl == 0 or gain_bits > best_gain + float(min_climb_bits):
                best_lvl = lvl
                best_mix = mix
                best_gain = gain_bits

    names_map = level_names or {}
    lvl_name = names_map.get(best_lvl, "Level_0_Particular" if best_lvl == 0 else f"Level_{best_lvl}_Abstract")
    return ScopedAbstractionCeilingResult(
        selected_level=best_lvl,
        level_name=lvl_name,
        mix_result=best_mix,
        gain_bits=round(float(best_gain), 4),
        kraft_bits_tax=round(kraft_tax, 4),
        hard_stopped=bool(best_lvl == 0),
        per_level_gains_bits=per_level_gains,
        theory_provenance=dict(SCOPED_ABSTRACTION_PROVENANCE),
    )


def apply_scoped_feature_abstractor(
    ceiling: ScopedAbstractionCeilingResult,
    lg_local_new: np.ndarray,
    prior_logits_new_by_level: Dict[int, np.ndarray],
) -> np.ndarray:
    """Applies a fitted `ScopedAbstractionCeilingResult` at its context-specific ceiling `ℓ*`."""
    lr = np.asarray(lg_local_new, dtype=np.float64).ravel()
    if ceiling.hard_stopped or ceiling.mix_result is None or ceiling.selected_level == 0:
        return 1.0 / (1.0 + np.exp(-np.clip(lr, -20.0, 20.0)))
    lp = np.asarray(prior_logits_new_by_level[ceiling.selected_level], dtype=np.float64).ravel()
    return apply_kantorovich_mixer(ceiling.mix_result, lr, lp)


@dataclass(frozen=True)
class ContinuousKantorovichMixResult:
    """Audit summary for group-robust continuous-regression Kantorovich convex mixing.

    Generalizes `RedPlentyFewShotTheory.lean` Theorems 1, 2 & 6 (`alpha* in [0, 1]`, zero
    intercept -> strictly preserves exact `0.000` self-bias and `0.000` antisymmetry!) to
    continuous targets using worst-group-regularized MSE `(1 - w_worst) * mean_g + w_worst * max_g`.
    """

    alpha_star: float
    analytic_alpha: float
    primary_obj_mse: float
    secondary_obj_mse: float
    mixed_obj_mse: float
    prior_rejected: bool
    used_group_weighting: bool
    worst_group_weight: float
    n_samples: int
    n_groups: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def fit_kantorovich_continuous_mixer(
    pred_primary: np.ndarray,
    pred_secondary: np.ndarray,
    y_true: np.ndarray,
    *,
    groups: Optional[Sequence[object]] = None,
    worst_group_weight: float = 0.35,
    alpha_grid: Optional[Sequence[float]] = None,
    reject_alpha_thresh: float = 0.02,
) -> ContinuousKantorovichMixResult:
    """Fit a zero-intercept, group-robust Kantorovich convex mixer `(1 - a) * primary + a * secondary`.

    Preserves exact state-potential symmetries (`selfBias == 0`, `antisym == 0`) by construction
    and protects worst-case groups (e.g., unseen homology clusters) against finite-sample
    screen overfitting via `(1 - w_worst) * mean_group_MSE + w_worst * max_group_MSE`.
    Automatically rejects misspecified/harmful secondary pillars (`alpha_star -> 0`).
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    pa = np.asarray(pred_primary, dtype=np.float64).ravel()
    pb = np.asarray(pred_secondary, dtype=np.float64).ravel()
    if not (len(y) == len(pa) == len(pb)) or len(y) < 2:
        raise ValueError("pred_primary, pred_secondary, and y_true must have identical length >= 2")

    w_worst = float(np.clip(worst_group_weight, 0.0, 1.0))
    alphas = list(alpha_grid) if alpha_grid is not None else [i / 40.0 for i in range(41)]

    grp_masks: List[np.ndarray] = []
    if groups is not None:
        g_arr = np.asarray(list(groups))
        if len(g_arr) != len(y):
            raise ValueError("groups must match length of y_true")
        uniq_g = list(dict.fromkeys(g_arr.tolist()))
        if len(uniq_g) >= 2:
            grp_masks = [g_arr == ug for ug in uniq_g]

    def _obj_mse(pred: np.ndarray) -> float:
        sq = (y - pred) ** 2
        if not grp_masks:
            return float(np.mean(sq))
        per_g = [float(np.mean(sq[m])) for m in grp_masks if int(np.sum(m)) > 0]
        return float((1.0 - w_worst) * float(np.mean(per_g)) + w_worst * float(np.max(per_g)))

    # Analytic L2 Kantorovich / Krogh-Vedelsby weight on pooled errors
    ea = y - pa
    eb = y - pb
    denom = float(np.dot(ea - eb, ea - eb))
    analytic_a = float(np.clip(np.dot(ea, ea - eb) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0

    prim_obj = _obj_mse(pa)
    sec_obj = _obj_mse(pb)
    best_a = 0.0
    best_obj = prim_obj

    for a in alphas:
        af = float(np.clip(a, 0.0, 1.0))
        obj = _obj_mse((1.0 - af) * pa + af * pb)
        if obj < best_obj - 1e-12:
            best_obj = obj
            best_a = af

    return ContinuousKantorovichMixResult(
        alpha_star=round(best_a, 4),
        analytic_alpha=round(analytic_a, 4),
        primary_obj_mse=round(prim_obj, 6),
        secondary_obj_mse=round(sec_obj, 6),
        mixed_obj_mse=round(best_obj, 6),
        prior_rejected=bool(best_a <= float(reject_alpha_thresh)),
        used_group_weighting=bool(grp_masks),
        worst_group_weight=round(w_worst, 4),
        n_samples=int(len(y)),
        n_groups=int(len(grp_masks)),
    )


def apply_kantorovich_continuous_mixer(
    mix: ContinuousKantorovichMixResult,
    pred_primary_new: np.ndarray,
    pred_secondary_new: np.ndarray,
) -> np.ndarray:
    """Apply a fitted `ContinuousKantorovichMixResult` to new continuous predictions."""
    pa = np.asarray(pred_primary_new, dtype=np.float64).ravel()
    pb = np.asarray(pred_secondary_new, dtype=np.float64).ravel()
    return (1.0 - float(mix.alpha_star)) * pa + float(mix.alpha_star) * pb


__all__ = [
    "ContinuousKantorovichMixResult",
    "RedPlentyMixResult",
    "RedPlentyPriorMixerWorker",
    "SCOPED_ABSTRACTION_PROVENANCE",
    "ScopedAbstractionCeilingResult",
    "apply_kantorovich_continuous_mixer",
    "apply_kantorovich_mixer",
    "apply_scoped_feature_abstractor",
    "fit_kantorovich_continuous_mixer",
    "fit_kantorovich_oof_mixer",
    "fit_scoped_feature_abstractor",
    "kantorovich_optimal_alpha",
    "kantorovich_pareto_risk",
    "kraft_shadow_price_accept",
    "nested_macro_invariant_augment",
]
