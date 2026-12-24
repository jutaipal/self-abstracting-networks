"""Track 2 PWM500 v2 panel utilities, imperfect partial prior construction, and metrics.

Reuses pinned PowerPanel (benchmarks/pwm500/v2/power.py), Panel/families/check_splits
(benchmarks/pwm500/data.py), and smooth scan (benchmarks/pwm500/models.py) directly without
duplicating simulator logic.

Information boundary (per AGENTS.md):
  - De novo arms receive ZERO JASPAR PWMs, ZERO motif IDs, and ZERO family labels.
  - Partial-prior arms receive an explicitly documented imperfect prior bank:
      * 60% of active PWMs (stratified across rare_strong, common_strong, rare_weak, common_weak)
        perturbed with realistic in-vitro-to-in-vivo column noise (~20-25% TV shift),
      * 100% of the 128 decoy PWMs (unlabelled — learner does not know which priors are active vs decoy),
      * 40% of active PWMs (including 40% of rare_strong) are HELD OUT completely as missing motifs
        to test autonomous de novo discovery alongside prior polishing and decoy suppression.
      * Prior family IDs are computed ONLY from pairwise shift/strand similarity of the supplied
        perturbed prior PWMs themselves (never from held-out truth or decoy indicators).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_BENCH = HERE.parent.parent
PWM500_DIR = REPO_BENCH / "pwm500"
V2_DIR = PWM500_DIR / "v2"
VEP_DIR = REPO_BENCH / "vep_game"
for p in (str(HERE.parent), str(V2_DIR), str(PWM500_DIR), str(VEP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import C, DIGEST, L, M, W, check_splits, families as pwm_families  # noqa: E402
from power import PowerPanel  # noqa: E402


@dataclass
class PriorBank:
    """Explicitly scoped prior PWM bundle passed to prior-aware arms."""
    # Supplied perturbed log-odds filters (P, 4, W), base-centered & normalized
    filters_init: np.ndarray        # (P0, 4, W)
    thresholds_init: np.ndarray     # (P0,)
    family_ids_init: np.ndarray     # (P0,) computed purely from supplied prior PWMs
    filters_late: np.ndarray        # (P_late, 4, W) for mid_prior_add arm
    thresholds_late: np.ndarray     # (P_late,)
    family_ids_late: np.ndarray     # (P_late,)
    # Ground-truth audit metadata (NEVER passed to learner; used strictly for evaluation!)
    supplied_active_mask: np.ndarray  # (M,) bool of true panel motifs included in prior bank
    missing_active_mask: np.ndarray   # (M,) bool of true active motifs ABSENT from prior bank


def _pfm_to_centered_filter(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert probability matrices (K, 4, W) to base-centered log-odds filters & rough thresholds."""
    log_odds = np.log2(np.clip(p, 1e-3, 1.0) / 0.25).astype(np.float32)
    centered = log_odds - log_odds.mean(axis=1, keepdims=True)
    # Max possible motif score per PWM (used to set natural physical threshold ~0.65 * max_score)
    max_score = centered.max(axis=1).sum(axis=1)
    norms = np.sqrt((centered * centered).sum(axis=(1, 2), keepdims=True) + 1e-8)
    unit_f = centered / norms
    # Threshold in unit-normalized filter score space
    thr = (0.62 * max_score / norms.reshape(-1)).astype(np.float32)
    return unit_f, thr


def _compute_prior_families(p_prior: np.ndarray, thr_cos: float = 0.80) -> np.ndarray:
    """Cluster supplied prior probability matrices purely by shift/strand cosine (no truth labels)."""
    K = p_prior.shape[0]
    if K == 0:
        return np.zeros((0,), dtype=np.int64)
    x = p_prior.transpose(0, 2, 1) - 0.25
    x = x / np.sqrt((x * x).sum((1, 2), keepdims=True) + 1e-12)
    sims = np.zeros((K, K), dtype=np.float64)
    for y in (x, x[:, ::-1, ::-1]):
        for shift in range(-W + 1, W):
            i, j = max(0, shift), max(0, -shift)
            a = x[:, i : W - j].reshape(K, -1)
            b = y[:, j : W - i].reshape(K, -1)
            np.maximum(sims, a @ b.T, out=sims)
    labels = np.arange(K, dtype=np.int64)
    for i, j in zip(*np.where(np.triu(sims >= thr_cos, 1))):
        labels[labels == labels[j]] = labels[i]
    # Mark singleton clusters as -1 (ungrouped) so Hasse only pools genuine multi-member families
    counts = np.bincount(labels, minlength=K)
    out = np.where(counts[labels] >= 2, labels, -1)
    return out.astype(np.int64)


def build_imperfect_partial_prior(
    panel: PowerPanel,
    keep_active_frac: float = 0.60,
    perturb_strength: float = 0.28,
    seed_offset: int = 9901,
) -> PriorBank:
    """Construct a realistic imperfect partial prior bank from PowerPanel PWMs.

    - Keeps `keep_active_frac` of active motifs stratified across panel.groups so both supplied
      and missing subsets contain rare_strong, common_strong, rare_weak, and common_weak motifs.
    - Includes ALL 128 decoy PWMs (shuffled together with active priors; learner sees no labels).
    - Perturbs every supplied PFM by mixing with Dirichlet/uniform noise (~20-25% column TV shift)
      to mimic in-vitro HT-SELEX to in-vivo binding shifts.
    - Also provides a clean 50/50 early/late split for testing mid-training prior addition.
    """
    rng = np.random.default_rng([panel.seed, seed_offset])
    active_ids = np.where(panel.kind > 0)[0]
    decoy_ids = np.where(panel.kind == 0)[0]

    supplied_active = np.zeros(M, dtype=bool)
    # Stratify selection across the 4 frequency x effect cells + remaining active motifs
    covered = np.zeros(M, dtype=bool)
    for gname in ("rare_strong", "common_strong", "rare_weak", "common_weak"):
        ids = np.where(panel.groups[gname])[0]
        covered[ids] = True
        k_keep = max(1, int(round(keep_active_frac * len(ids)))) if len(ids) > 0 else 0
        if k_keep > 0:
            chosen = rng.choice(ids, size=k_keep, replace=False)
            supplied_active[chosen] = True

    rem_active = np.where((panel.kind > 0) & (~covered))[0]
    if len(rem_active) > 0:
        k_rem = int(round(keep_active_frac * len(rem_active)))
        if k_rem > 0:
            supplied_active[rng.choice(rem_active, size=k_rem, replace=False)] = True

    missing_active = (panel.kind > 0) & (~supplied_active)
    all_prior_ids = np.concatenate([np.where(supplied_active)[0], decoy_ids])
    rng.shuffle(all_prior_ids)

    # Perturb supplied PFMs realistically (mix true column probs with random simplex noise)
    p_orig = panel.p[all_prior_ids].copy()  # (P, 4, W)
    noise = rng.dirichlet(np.ones(4), size=(len(all_prior_ids), W)).transpose(0, 2, 1).astype(np.float32)
    valid = panel.valid[all_prior_ids][:, None, :]
    p_pert = np.where(valid, (1.0 - perturb_strength) * p_orig + perturb_strength * noise, 0.25).astype(np.float32)
    p_pert = p_pert / p_pert.sum(axis=1, keepdims=True)

    f_all, thr_all = _pfm_to_centered_filter(p_pert)
    fam_all = _compute_prior_families(p_pert, thr_cos=0.80)

    # 50/50 split for mid_prior_add arm
    mid = len(all_prior_ids) // 2
    p_early, p_late = p_pert[:mid], p_pert[mid:]
    fam_early = _compute_prior_families(p_early, thr_cos=0.80)
    fam_late = _compute_prior_families(p_late, thr_cos=0.80)
    # Offset late family IDs so early/late IDs never collide accidentally (re-clustered jointly on append!)
    fam_late = np.where(fam_late >= 0, fam_late + (int(fam_early.max()) + 1 if fam_early.size else 0), -1)

    return PriorBank(
        filters_init=f_all,
        thresholds_init=thr_all,
        family_ids_init=fam_all,
        filters_late=f_all[mid:].copy(),
        thresholds_late=thr_all[mid:].copy(),
        family_ids_late=fam_late,
        supplied_active_mask=supplied_active,
        missing_active_mask=missing_active,
    )


def _ap(truth: np.ndarray, score: np.ndarray) -> float:
    if truth.sum() == 0:
        return 0.0
    order = np.argsort(-score)
    end = np.r_[np.diff(score[order]) != 0, True]
    tp = truth[order].cumsum()[end]
    return float(np.diff(np.r_[0, tp]) @ (tp / (np.flatnonzero(end) + 1)) / truth.sum())


def evaluate_pwm500_predictions(
    panel: PowerPanel,
    clean: np.ndarray,
    delta: np.ndarray,
    pred_test: np.ndarray,
    pred_pre: np.ndarray,
    pred_post: np.ndarray,
    reps: int,
    prior_bank: PriorBank | None = None,
) -> dict[str, float]:
    """Evaluate PWM500 v2 predictions with matched-specificity rare_strong recovery and
    supplied-vs-missing breakdown (separating prior polishing from de novo discovery!)."""
    diff = (pred_post - pred_pre).reshape(M, reps, C)
    truth = delta.reshape(M, reps, C).mean(axis=1)
    response = diff.mean(axis=1)
    err = np.abs(pred_test - clean).ravel()

    mse = float(np.mean(err ** 2))
    y_var = float(np.var(clean))
    clean_r2 = 1.0 - mse / max(y_var, 1e-12)

    null = panel.kind == 0
    weak = panel.kind == 1
    strong = panel.kind == 2
    mask = np.abs(truth) > 0.01

    hit = ((response * np.sign(truth) >= 0.5 * np.abs(truth)) & mask).sum(axis=1) / mask.sum(axis=1).clip(1)
    detected = (hit >= 0.75) & (~null)
    resp_amp = np.abs(response).max(axis=1)

    # Split 128 decoys deterministically into 64 calibration + 64 held-out decoys (matches pwm500-v2-feedback)
    null_idx = np.where(null)[0]
    cal_null = null_idx[: len(null_idx) // 2]
    held_null = null_idx[len(null_idx) // 2 :]
    thr95 = float(np.quantile(resp_amp[cal_null], 0.95)) if len(cal_null) > 0 else 0.5
    held_spec95 = float(np.mean(resp_amp[held_null] <= thr95)) if len(held_null) > 0 else 1.0

    rs = panel.groups["rare_strong"]
    rs_detected_95 = detected & (resp_amp > thr95)

    out: dict[str, float] = {
        "mse": mse,
        "clean_r2": clean_r2,
        "p99": float(np.quantile(err, 0.99)),
        "wild": float(np.mean(err > 3.0)),
        "specificity": float(np.mean(resp_amp[null] < 0.5)),
        "held_spec95": held_spec95,
        "null_power": float(np.mean(response[null] ** 2)),
        "decoy_rms": float(np.sqrt(np.mean(response[null] ** 2))),
        "false_count": float(np.sum(resp_amp[null] >= 0.5)),
        "rare_strong_ap": _ap(rs[rs | null], resp_amp[rs | null]),
        "rare_strong_sens": float(hit[rs].mean()) if rs.any() else 0.0,
        "rare_strong_rate_spec95": float(rs_detected_95[rs].mean()) if rs.any() else 0.0,
        "rare_strong_found_spec95": float(rs_detected_95[rs].sum()),
        "rare_strong_total": float(rs.sum()),
        "common_strong_rate_spec95": float(rs_detected_95[panel.groups["common_strong"]].mean()),
        "rare_weak_rate_spec95": float(rs_detected_95[panel.groups["rare_weak"]].mean()),
        "common_weak_rate_spec95": float(rs_detected_95[panel.groups["common_weak"]].mean()),
        "all_active_rate_spec95": float(rs_detected_95[~null].mean()),
    }

    if prior_bank is not None:
        sup_rs = rs & prior_bank.supplied_active_mask
        mis_rs = rs & prior_bank.missing_active_mask
        out["supplied_rs_rate95"] = float(rs_detected_95[sup_rs].mean()) if sup_rs.any() else 0.0
        out["missing_rs_rate95"] = float(rs_detected_95[mis_rs].mean()) if mis_rs.any() else 0.0
        out["supplied_active_rate95"] = float(rs_detected_95[prior_bank.supplied_active_mask].mean())
        out["missing_active_rate95"] = float(rs_detected_95[prior_bank.missing_active_mask].mean())

    return out
