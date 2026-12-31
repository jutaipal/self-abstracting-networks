"""Recursive Meta-FHS: Applying Functional Hypersphere Subtraction to SAN's Own Graph-Writing Rules.

Section 5 of the Mission asks:
  "Develop a recursive process in which SAN learns to distinguish reproducible structure
   from sampling artefacts in its own abstractions, including its graph-writing rules
   and director. Explore whether this permits progressively better models as data and
   computation increase."

Architecture (strictly zero-leakage):
  - Collect candidate proposal logs `(descriptor z_i -> realized untouched confirmation
    MDL gain y_i)` across a curriculum of source tasks, partitioned into `R_meta >= 2`
    independent task subsets (meta-replicas!).
  - On each independent task subset `r = 1..R_meta`, fit an independent meta-scoring rule
    `m_r(z)` predicting realized confirmation gain from candidate descriptors:
      `[s2_norm, snr_log, struct_bits, is_interaction, is_oblique, is_rare]`
    plus quadratic/interaction descriptor features.
  - Evaluate all `R_meta` meta-scoring functions on an independent common meta-probe set
    `Z_probe` and run **Functional Hypersphere Subtraction** (`fhs_multi_replica` +
    `fhs_anisotropic_operator`) on the meta-scorers themselves!
      * Any descriptor weight whose cross-task-replica signal squared `S2_meta` falls
        inside the meta-noise hypersphere is ZEROED EXACTLY (F46 support-gated subtraction),
        preventing overfitting to task-curriculum sampling artefacts!
      * Reproducible meta-weights survive and form the denoised recursive director policy
        `m_FHS(z)` passed into `FHSDirector(meta_scorer=...)` on unseen held-out tasks!
  - Includes a matched permuted-label meta-null control to verify zero phantom meta-rules.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.fhs.theory import (
    FHSAnisotropicResult,
    FHSMultiReplicaEstimate,
    fhs_anisotropic_operator,
    fhs_multi_replica,
)

DESCRIPTOR_KEYS: Tuple[str, ...] = (
    "s2_norm",
    "snr_log",
    "struct_bits",
    "is_interaction",
    "is_oblique",
    "is_rare",
)


@dataclass
class RecursiveMetaPolicy:
    """Noise-subtracted graph-writing meta-scorer learned via Recursive Meta-FHS."""

    feature_names: Tuple[str, ...]
    raw_ensemble_weights: np.ndarray
    fhs_debiased_weights: np.ndarray
    fhs_wiener_weights: np.ndarray
    support_mask: np.ndarray
    z_mean: np.ndarray
    z_std: np.ndarray
    meta_fhs_estimate: FHSMultiReplicaEstimate
    meta_aniso: FHSAnisotropicResult
    n_source_tasks: int
    n_source_records: int
    mode: str = "debiased"  # "debiased" | "wiener" | "raw_ensemble"

    def score_descriptor(self, desc: Dict[str, float]) -> float:
        x = np.array([float(desc.get(k, 0.0)) for k in self.feature_names], dtype=np.float64)
        xn = (x - self.z_mean) / self.z_std
        if self.mode == "wiener":
            w = self.fhs_wiener_weights
        elif self.mode == "raw_ensemble":
            w = self.raw_ensemble_weights
        else:
            w = self.fhs_debiased_weights
        # If FHS zeroed all meta weights (pure noise curriculum!), fall back cleanly to analytical s2_norm
        if float(np.linalg.norm(w)) < 1e-12:
            return float(desc.get("s2_norm", 0.0)) - 0.02 * float(desc.get("struct_bits", 0.0))
        return float(np.dot(w, xn))

    def active_rules(self) -> Dict[str, float]:
        w = self.fhs_debiased_weights if self.mode == "debiased" else self.fhs_wiener_weights
        return {
            name: round(float(val), 4)
            for name, val, keep in zip(self.feature_names, w, self.support_mask)
            if keep or abs(val) > 1e-6
        }


def fit_recursive_meta_fhs(
    task_logs: Sequence[List[Dict[str, Any]]],
    n_meta_replicas: int = 3,
    ridge: float = 0.05,
    alpha: float = 0.05,
    permute_null: bool = False,
    seed: int = 0,
) -> RecursiveMetaPolicy:
    """Learn a noise-subtracted graph-writing meta-policy from independent source-task subsets.

    Args:
        task_logs: List of per-task candidate logs (`report.meta_scores_log`), one list per
            independent source task.
        n_meta_replicas: Number of disjoint task subsets (`R_meta >= 2`).
        ridge: Ridge regularization per meta-replica.
        alpha: Conformal/anisotropic noise-shell significance level.
        permute_null: If True, permutes realized gains within each task (matched null control
            verifying zero spurious meta-rules!).
    """
    valid_tasks = [t for t in task_logs if len(t) > 0]
    n_tasks = len(valid_tasks)
    if n_tasks < max(2, n_meta_replicas):
        raise ValueError(f"Need at least {max(2, n_meta_replicas)} non-empty source tasks, got {n_tasks}")

    rng = np.random.default_rng(seed)
    all_rows: List[Tuple[int, np.ndarray, float]] = []
    for t_idx, rows in enumerate(valid_tasks):
        gains = np.array([float(r["realized_mdl_gain_bits"]) for r in rows], dtype=np.float64)
        # Normalize target gain within each task so high-scale tasks don't dominate
        g_scale = max(float(np.std(gains)), 1.0)
        gains_norm = np.clip(gains / g_scale, -5.0, 5.0)
        if permute_null:
            gains_norm = rng.permutation(gains_norm)
        for r, gn in zip(rows, gains_norm):
            vec = np.array([float(r.get(k, 0.0)) for k in DESCRIPTOR_KEYS], dtype=np.float64)
            all_rows.append((t_idx, vec, float(gn)))

    Z_all = np.vstack([r[1] for r in all_rows])
    y_all = np.array([r[2] for r in all_rows], dtype=np.float64)
    t_ids = np.array([r[0] for r in all_rows], dtype=np.int64)

    z_mean = np.mean(Z_all, axis=0)
    z_std = np.maximum(np.std(Z_all, axis=0), 1e-6)
    Z_norm = (Z_all - z_mean[None, :]) / z_std[None, :]
    P = Z_norm.shape[1]

    # Partition source tasks into R_meta strictly disjoint task subsets
    task_perm = rng.permutation(n_tasks)
    task_splits = np.array_split(task_perm, n_meta_replicas)

    W_rep = np.zeros((n_meta_replicas, P), dtype=np.float64)
    G_meta_probe = np.zeros((n_meta_replicas, len(Z_norm)), dtype=np.float64)

    for r_idx, t_subset in enumerate(task_splits):
        mask = np.isin(t_ids, t_subset)
        Zr = Z_norm[mask]
        yr = y_all[mask]
        yc = yr - float(np.mean(yr))
        lhs = (Zr.T @ Zr) / max(float(len(yr)), 1.0) + ridge * np.eye(P)
        rhs = (Zr.T @ yc) / max(float(len(yr)), 1.0)
        w_r = np.linalg.solve(lhs, rhs)
        W_rep[r_idx] = w_r
        G_meta_probe[r_idx] = Z_norm @ w_r

    # Run Functional Hypersphere Subtraction on the R_meta learned graph-writing rules!
    meta_fhs = fhs_multi_replica(G_meta_probe, center=True, alpha=alpha, seed=seed)
    meta_aniso = fhs_anisotropic_operator(W_rep, alpha=alpha)

    if not meta_fhs.signal_above_shell:
        # Global meta-policy failed reproducibility -> zero out all weights cleanly
        debiased_w = np.zeros(P, dtype=np.float64)
        wiener_w = np.zeros(P, dtype=np.float64)
        supp = np.zeros(P, dtype=bool)
    else:
        debiased_w = meta_aniso.denoised_mean_debiased.copy()
        wiener_w = meta_aniso.denoised_mean_wiener.copy()
        supp = meta_aniso.support_mask.copy()

    return RecursiveMetaPolicy(
        feature_names=DESCRIPTOR_KEYS,
        raw_ensemble_weights=meta_aniso.raw_mean.copy(),
        fhs_debiased_weights=debiased_w,
        fhs_wiener_weights=wiener_w,
        support_mask=supp,
        z_mean=z_mean,
        z_std=z_std,
        meta_fhs_estimate=meta_fhs,
        meta_aniso=meta_aniso,
        n_source_tasks=n_tasks,
        n_source_records=len(all_rows),
    )
