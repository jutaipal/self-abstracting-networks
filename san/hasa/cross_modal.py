"""Cross-Modal OOD Detection, Feature Reconciliation & Precision-Weighted Injection (`san.hasa.cross_modal`).

Pure stdlib + NumPy implementation (zero PyTorch / SciPy / scikit-learn / pandas).

Designed for cross-modal scientific domains such as **DMS (per-mutation stability/fitness)**
and **NMR (per-residue chemical shifts, S² order parameters, R2/R1, R_ex)** where:
  1. Two datasets/files may be OOD (different schemas, shifted distributions, or asymmetric
     missing-modality blocks) — detected **automatically** via `detect_cross_modal_ood` /
     `detect_cross_modal_ood_files`.
  2. Modalities carry separate experimental nuisances (e.g., DMS protease/selection bias vs.
     NMR pH/temperature/spectrometer-field referencing offset) — removed strictly via
     training-fold nuisance projection before aligning the shared physical anchor manifold.
  3. One modality (e.g., NMR) is missing on most proteins or OOD test proteins — bridged via
     protein-/group-disjoint cross-validated ridge/SVD alignment gated by `TopologicalPeeler`
     + OOF $R^2$ GIGO rejection, and injected with exact **Kantorovich precision shrinkage**
     (`alpha(x) = V_prior / (V_prior + V_bridge(x))`), shrinking smoothly to 0 as OOD leverage
     grows or whenever modalities are genuinely unrelated (zero hallucinated transfer!).
  4. Sample-size imbalance (e.g., 100k DMS rows vs. 1k NMR residues) is corrected via capped
     Novozhilov modality-balanced weights.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .orchestrator import ExternalEKIPillar
from .red_plenty import kantorovich_optimal_alpha
from .topology import TopologicalPeeler, _standardize
from .types import PillarProposal


# ==============================================================================
# 1. AUTOMATIC CROSS-MODAL & OOD DETECTION (ZERO MANUAL LABELS REQUIRED)
# ==============================================================================
@dataclass
class OODModalityReport:
    """Automatic diagnostic report comparing two datasets or files for OOD / cross-modal shift."""

    verdict: str  # "iid" | "covariate_shift" | "missing_modality_block" | "distinct_modality_schema"
    is_ood: bool
    n_samples_a: int
    n_samples_b: int
    n_features_a: int
    n_features_b: int
    schema_overlap: float
    asymmetric_missing_cols: List[int] = field(default_factory=list)
    domain_oof_auc: float = 0.5
    centroid_mahalanobis: float = 0.0
    cov_divergence: float = 0.0
    ood_support_fraction: float = 0.0
    recommended_action: str = "direct_merge"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties via average rank
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_r
        i = j
    sum_pos = float(np.sum(ranks[y == 1]))
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _oof_domain_classifier_auc(Xa: np.ndarray, Xb: np.ndarray, seed: int = 42) -> float:
    """Fast 3-fold pure-NumPy L2 logistic classifier AUC distinguishing Dataset A vs. Dataset B."""
    rng = np.random.default_rng(seed)
    na, nb = len(Xa), len(Xb)
    # Subsample cleanly if huge so OOD detection stays <20ms
    if na > 400:
        Xa = Xa[rng.choice(na, 400, replace=False)]
    if nb > 400:
        Xb = Xb[rng.choice(nb, 400, replace=False)]
    X = np.vstack([Xa, Xb])
    y = np.concatenate([np.zeros(len(Xa), dtype=np.float64), np.ones(len(Xb), dtype=np.float64)])
    n, d = X.shape
    if n < 12 or d == 0:
        return 0.5
    perm = rng.permutation(n)
    oof = np.full(n, 0.5, dtype=np.float64)
    k_folds = 3
    for f in range(k_folds):
        va_idx = perm[f::k_folds]
        tr_idx = np.setdiff1d(perm, va_idx, assume_unique=True)
        if len(tr_idx) < 4 or len(va_idx) < 2:
            continue
        mu = X[tr_idx].mean(axis=0)
        sd = np.where(X[tr_idx].std(axis=0) > 1e-8, X[tr_idx].std(axis=0), 1.0)
        Ztr = np.hstack([(X[tr_idx] - mu) / sd, np.ones((len(tr_idx), 1))])
        Zva = np.hstack([(X[va_idx] - mu) / sd, np.ones((len(va_idx), 1))])
        ytr = y[tr_idx]
        # 8-step Newton L2 logistic (fast, exact, well-regularized)
        w = np.zeros(d + 1, dtype=np.float64)
        lam = max(2.0, 0.1 * d)
        I_reg = np.eye(d + 1, dtype=np.float64) * lam
        I_reg[-1, -1] = 1e-4
        for _ in range(8):
            p = 1.0 / (1.0 + np.exp(-np.clip(Ztr @ w, -18.0, 18.0)))
            wt = np.maximum(p * (1.0 - p), 1e-4)
            g = Ztr.T @ (p - ytr) + I_reg @ w
            H = (Ztr.T * wt[None, :]) @ Ztr + I_reg
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            w -= step
            if float(np.linalg.norm(step)) < 1e-4:
                break
        oof[va_idx] = Zva @ w
    return _roc_auc_binary(y, oof)


def detect_cross_modal_ood(
    X_a: np.ndarray,
    X_b: np.ndarray,
    *,
    feature_names_a: Optional[Sequence[str]] = None,
    feature_names_b: Optional[Sequence[str]] = None,
    auc_ood_threshold: float = 0.65,
    missing_gap_threshold: float = 0.35,
    seed: int = 42,
) -> OODModalityReport:
    """Automatically detects whether two datasets (`X_a`, `X_b`) are i.i.d., covariate-shifted,
    missing a modality block, or distinct cross-modal schemas — zero manual labels needed!"""
    Xa = np.atleast_2d(np.asarray(X_a, dtype=np.float64))
    Xb = np.atleast_2d(np.asarray(X_b, dtype=np.float64))
    na, da = Xa.shape
    nb, db = Xb.shape

    # 1. Schema / column compatibility check
    shared_a_idx: List[int] = []
    shared_b_idx: List[int] = []
    if feature_names_a is not None and feature_names_b is not None:
        na_list = [str(c) for c in feature_names_a]
        nb_list = [str(c) for c in feature_names_b]
        b_map = {name: i for i, name in enumerate(nb_list)}
        for i, name in enumerate(na_list):
            if name in b_map:
                shared_a_idx.append(i)
                shared_b_idx.append(b_map[name])
        union_n = max(len(set(na_list) | set(nb_list)), 1)
        schema_overlap = len(shared_a_idx) / union_n
    else:
        schema_overlap = 1.0 if da == db else (min(da, db) / max(da, db, 1))
        if da == db:
            shared_a_idx = list(range(da))
            shared_b_idx = list(range(db))

    if schema_overlap < 0.5 or len(shared_a_idx) == 0:
        return OODModalityReport(
            verdict="distinct_modality_schema",
            is_ood=True,
            n_samples_a=na,
            n_samples_b=nb,
            n_features_a=da,
            n_features_b=db,
            schema_overlap=round(schema_overlap, 4),
            domain_oof_auc=1.0,
            recommended_action=(
                "Use CrossModalReconciler + ModalityFeatureInjector via shared anchor columns or "
                "overlapping entity/residue keys (do not concatenate directly)."
            ),
        )

    Sa = Xa[:, shared_a_idx]
    Sb = Xb[:, shared_b_idx]

    # 2. Asymmetric missing-modality block detection (e.g., NMR columns NaN in DMS file!)
    miss_a = np.mean(~np.isfinite(Sa), axis=0)
    miss_b = np.mean(~np.isfinite(Sb), axis=0)
    asym_cols = [int(i) for i in range(len(shared_a_idx)) if abs(float(miss_a[i] - miss_b[i])) >= missing_gap_threshold]

    # Evaluate distribution shift strictly on mutually finite shared columns
    clean_cols = [
        i for i in range(len(shared_a_idx))
        if float(miss_a[i]) < 0.5 and float(miss_b[i]) < 0.5
    ]
    if len(clean_cols) == 0:
        return OODModalityReport(
            verdict="missing_modality_block",
            is_ood=True,
            n_samples_a=na,
            n_samples_b=nb,
            n_features_a=da,
            n_features_b=db,
            schema_overlap=round(schema_overlap, 4),
            asymmetric_missing_cols=asym_cols,
            domain_oof_auc=1.0,
            recommended_action="Reconcile missing modality columns via CrossModalReconciler + precision-weighted ModalityFeatureInjector.",
        )

    Ca = Sa[:, clean_cols].copy()
    Cb = Sb[:, clean_cols].copy()
    # Impute rare isolated NaNs with per-dataset column median for OOD diagnostics only
    for j in range(Ca.shape[1]):
        ma = ~np.isfinite(Ca[:, j])
        if np.any(ma):
            Ca[ma, j] = float(np.nanmedian(Ca[:, j]))
        mb = ~np.isfinite(Cb[:, j])
        if np.any(mb):
            Cb[mb, j] = float(np.nanmedian(Cb[:, j]))

    auc = _oof_domain_classifier_auc(Ca, Cb, seed=seed)

    # 3. Centroid Mahalanobis shift, correlation/covariance divergence & support OOD fraction
    mu_a = Ca.mean(axis=0)
    mu_b = Cb.mean(axis=0)
    sd_a = np.where(Ca.std(axis=0) > 1e-8, Ca.std(axis=0), 1.0)
    Za = (Ca - mu_a) / sd_a
    Zb = (Cb - mu_a) / sd_a
    cov_a = (Za.T @ Za) / max(len(Za) - 1, 1) + 0.1 * np.eye(Za.shape[1])
    cov_b = ((Zb - Zb.mean(axis=0)).T @ (Zb - Zb.mean(axis=0))) / max(len(Zb) - 1, 1) + 0.1 * np.eye(Zb.shape[1])
    cov_pool = 0.5 * (cov_a + cov_b)
    d_mu = (mu_b - mu_a) / sd_a
    try:
        maha = float(math.sqrt(max(0.0, float(d_mu @ np.linalg.solve(cov_pool, d_mu))) / max(len(clean_cols), 1)))
    except np.linalg.LinAlgError:
        maha = float(np.linalg.norm(d_mu) / math.sqrt(max(len(clean_cols), 1)))
    cov_div = float(np.linalg.norm(cov_a - cov_b, ord="fro") / max(np.linalg.norm(cov_a, ord="fro"), 1e-9))

    # Support coverage: fraction of B outside 95th percentile radial Mahalanobis shell of A
    try:
        inv_cov_a = np.linalg.inv(cov_a)
        r2_a = np.sum((Za @ inv_cov_a) * Za, axis=1)
        r2_b = np.sum((Zb @ inv_cov_a) * Zb, axis=1)
    except np.linalg.LinAlgError:
        r2_a = np.sum(Za * Za, axis=1)
        r2_b = np.sum(Zb * Zb, axis=1)
    q95_a = float(np.quantile(r2_a, 0.95))
    ood_supp = float(np.mean(r2_b > q95_a))

    if len(asym_cols) > 0:
        verdict = "missing_modality_block"
        is_ood = True
        rec = (
            f"Detected {len(asym_cols)} asymmetrically missing modality column(s) "
            f"(anchor OOF AUC={auc:.2f}): fit CrossModalReconciler on observed rows and inject "
            "missing modality with Kantorovich precision shrinkage."
        )
    elif auc >= auc_ood_threshold or maha >= 0.65 or cov_div >= 0.45 or ood_supp >= 0.25:
        verdict = "covariate_shift"
        is_ood = True
        rec = (
            f"Detected cross-dataset OOD shift (AUC={auc:.2f}, Mahalanobis={maha:.2f}, "
            f"cov_div={cov_div:.2f}, OOD_support={ood_supp:.0%}): use modality nuisance removal, "
            "Kantorovich precision shrinkage, and group-disjoint Red Plenty mixing."
        )
    else:
        verdict = "iid"
        is_ood = False
        rec = "Datasets appear distribution-compatible (direct merge safe, still validate on group-disjoint confirm)."

    return OODModalityReport(
        verdict=verdict,
        is_ood=is_ood,
        n_samples_a=na,
        n_samples_b=nb,
        n_features_a=da,
        n_features_b=db,
        schema_overlap=round(schema_overlap, 4),
        asymmetric_missing_cols=asym_cols,
        domain_oof_auc=round(auc, 4),
        centroid_mahalanobis=round(maha, 4),
        cov_divergence=round(cov_div, 4),
        ood_support_fraction=round(ood_supp, 4),
        recommended_action=rec,
    )


def _load_numeric_table(path: Union[str, Path]) -> Tuple[np.ndarray, Optional[List[str]]]:
    """Zero-pandas loader for CSV / TSV / NPZ / JSON numeric feature tables."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".npz":
        z = np.load(p, allow_pickle=False)
        key = "X" if "X" in z.files else z.files[0]
        names = [str(c) for c in z["feature_names"].tolist()] if "feature_names" in z.files else None
        return np.atleast_2d(np.asarray(z[key], dtype=np.float64)), names
    if suf == ".npy":
        return np.atleast_2d(np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)), None
    if suf == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "X" in obj:
            return np.atleast_2d(np.asarray(obj["X"], dtype=np.float64)), obj.get("feature_names")
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            keys = list(obj[0].keys())
            num_cols: List[str] = []
            rows: List[List[float]] = []
            for k in keys:
                vals = []
                ok = True
                for r in obj:
                    v = r.get(k)
                    if v is None or v == "" or str(v).lower() in ("nan", "na", "none"):
                        vals.append(float("nan"))
                    else:
                        try:
                            vals.append(float(v))
                        except (TypeError, ValueError):
                            ok = False
                            break
                if ok:
                    num_cols.append(k)
                    rows.append(vals)
            return np.asarray(rows, dtype=np.float64).T if rows else np.zeros((len(obj), 0)), num_cols
        return np.atleast_2d(np.asarray(obj, dtype=np.float64)), None

    # Default: CSV or TSV
    delim = "\t" if suf == ".tsv" else ","
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter=delim)
        raw_rows = [r for r in reader if r]
    if not raw_rows:
        return np.zeros((0, 0), dtype=np.float64), []
    header = raw_rows[0]
    # Check if row 0 is a header (contains any non-numeric token)
    has_header = False
    for tok in header:
        try:
            float(tok)
        except ValueError:
            has_header = True
            break
    data_rows = raw_rows[1:] if has_header else raw_rows
    col_names = [h.strip() for h in header] if has_header else [f"c{i}" for i in range(len(header))]
    keep_names: List[str] = []
    col_arrays: List[List[float]] = []
    for ci, cname in enumerate(col_names):
        vals: List[float] = []
        n_valid = 0
        is_str_col = False
        for r in data_rows:
            tok = r[ci].strip() if ci < len(r) else ""
            if tok == "" or tok.lower() in ("nan", "na", "null", "none"):
                vals.append(float("nan"))
            else:
                try:
                    vals.append(float(tok))
                    n_valid += 1
                except ValueError:
                    is_str_col = True
                    break
        if not is_str_col:
            keep_names.append(cname)
            col_arrays.append(vals)
    if not col_arrays:
        return np.zeros((len(data_rows), 0), dtype=np.float64), []
    return np.asarray(col_arrays, dtype=np.float64).T, keep_names


def detect_cross_modal_ood_files(
    path_a: Union[str, Path],
    path_b: Union[str, Path],
    *,
    auc_ood_threshold: float = 0.65,
    missing_gap_threshold: float = 0.35,
    seed: int = 42,
) -> OODModalityReport:
    """Point directly at two CSV/TSV/NPZ/JSON files and automatically spot OOD / cross-modal shift!"""
    Xa, names_a = _load_numeric_table(path_a)
    Xb, names_b = _load_numeric_table(path_b)
    return detect_cross_modal_ood(
        Xa,
        Xb,
        feature_names_a=names_a,
        feature_names_b=names_b,
        auc_ood_threshold=auc_ood_threshold,
        missing_gap_threshold=missing_gap_threshold,
        seed=seed,
    )


# ==============================================================================
# 2. MODALITY-BALANCED WEIGHTING (NOVOZHILOV IMBALANCE GUARD)
# ==============================================================================
def compute_modality_balanced_weights(
    modality_ids: Sequence[Any],
    *,
    max_weight_ratio: float = 20.0,
) -> np.ndarray:
    """Balances sample weights across modalities (e.g., 100k DMS rows vs. 1k NMR residues)
    so the smaller modality is not drowned out, capped by `max_weight_ratio` to avoid variance blow-up."""
    mids = np.asarray(modality_ids)
    n = len(mids)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    uniq, counts = np.unique(mids, return_counts=True)
    if len(uniq) <= 1:
        return np.ones(n, dtype=np.float64)
    target_per_mod = n / float(len(uniq))
    raw_w = np.empty(n, dtype=np.float64)
    for u, c in zip(uniq, counts):
        raw_w[mids == u] = target_per_mod / max(float(c), 1.0)
    min_w = float(np.min(raw_w))
    capped = np.minimum(raw_w, min_w * max(1.0, float(max_weight_ratio)))
    return capped / max(float(np.mean(capped)), 1e-12)


# ==============================================================================
# 3. CROSS-MODAL RECONCILER & KANTOROVICH PRECISION FEATURE INJECTOR
# ==============================================================================
@dataclass
class CrossModalBridgeReport:
    n_overlap_samples: int
    anchor_dim: int
    anchor_kept_dim: int
    target_modality_dim: int
    target_nuisance_removed: bool
    oof_r2_per_dim: List[float]
    mean_oof_r2: float
    accepted_target_dims: List[int]
    gigo_bridge_rejected: bool
    selected_ridge_alpha: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CrossModalReconciler:
    """Protein-/group-disjoint Cross-Modal Feature Reconciler (e.g. Structure/DMS anchor -> NMR).

    Fits strictly on overlapping training entities/sites:
      1. Optional modality-specific nuisance residualization (`Z_nuis_target`, e.g., NMR pH/temp/field)
         so experimental offsets never contaminate the shared physical subspace.
      2. Optional `TopologicalPeeler(gate="bh_fdr")` denoising on high-dimensional anchor space
         (strictly GIGO-safe; falls back cleanly to ridge on all anchors if low-dim or isolated causes).
      3. Group-disjoint K-fold CV ridge regression selecting `alpha` strictly out-of-fold,
         measuring per-dimension OOF $R^2$ and residual variance $V_{\\text{bridge}, j}$.
      4. Strict GIGO gate: any target modality dimension with OOF $R^2 < \\text{min\\_oof\\_r2}$
         is rejected (`alpha = 0`), preventing hallucinated cross-modal transfer on unrelated modalities!
    """

    def __init__(
        self,
        *,
        alpha_grid: Sequence[float] = (0.1, 1.0, 10.0, 50.0, 200.0),
        min_oof_r2: float = 0.08,
        use_topological_peeler: bool = True,
        peeler_alpha: float = 0.05,
        n_folds: int = 4,
        seed: int = 42,
    ) -> None:
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.min_oof_r2 = float(min_oof_r2)
        self.use_topological_peeler = bool(use_topological_peeler)
        self.peeler_alpha = float(peeler_alpha)
        self.n_folds = int(max(2, n_folds))
        self.seed = int(seed)

        self.mu_a_: Optional[np.ndarray] = None
        self.sd_a_: Optional[np.ndarray] = None
        self.mu_t_: Optional[np.ndarray] = None
        self.sd_t_: Optional[np.ndarray] = None
        self.anchor_mask_: Optional[np.ndarray] = None
        self.W_nuis_: Optional[np.ndarray] = None
        self.mu_nuis_: Optional[np.ndarray] = None
        self.sd_nuis_: Optional[np.ndarray] = None
        self.W_bridge_: Optional[np.ndarray] = None       # (d_a_kept + 1, d_t)
        self.inv_cov_anchor_: Optional[np.ndarray] = None
        self.anchor_n_: int = 1
        self.accepted_dims_: List[int] = []
        self.oof_r2_: Optional[np.ndarray] = None
        self.oof_resid_var_: Optional[np.ndarray] = None  # in standardized target units
        self.gigo_rejected_: bool = True
        self.report_: Optional[CrossModalBridgeReport] = None

    @staticmethod
    def _group_folds(n: int, groups: Optional[Sequence[Any]], k_folds: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        if groups is None:
            perm = rng.permutation(n)
            k = min(k_folds, n)
            return [(np.setdiff1d(perm, perm[f::k], assume_unique=True), perm[f::k]) for f in range(k)]
        g_arr = np.asarray(groups)
        uniq_g = np.unique(g_arr)
        if len(uniq_g) < 2:
            return CrossModalReconciler._group_folds(n, None, k_folds, seed)
        perm_g = rng.permutation(uniq_g)
        k = min(k_folds, len(perm_g))
        folds: List[Tuple[np.ndarray, np.ndarray]] = []
        for f in range(k):
            va_g = set(perm_g[f::k].tolist())
            va_mask = np.array([gv in va_g for gv in g_arr], dtype=bool)
            tr_idx = np.where(~va_mask)[0]
            va_idx = np.where(va_mask)[0]
            if len(tr_idx) >= 2 and len(va_idx) >= 1:
                folds.append((tr_idx, va_idx))
        return folds

    def clean_target_nuisance(
        self,
        X_target: np.ndarray,
        Z_nuisance: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Removes fitted modality-specific experimental nuisance (e.g., NMR pH/temp/field offset)
        and returns standardized target-modality coordinates."""
        if self.mu_t_ is None or self.sd_t_ is None:
            raise RuntimeError("Call fit() before clean_target_nuisance()")
        Xt = np.atleast_2d(np.asarray(X_target, dtype=np.float64))
        Zt = (Xt - self.mu_t_[None, :]) / self.sd_t_[None, :]
        if Z_nuisance is not None and self.W_nuis_ is not None and self.mu_nuis_ is not None and self.sd_nuis_ is not None:
            Zn = np.atleast_2d(np.asarray(Z_nuisance, dtype=np.float64))
            Zn_s = (Zn - self.mu_nuis_[None, :]) / self.sd_nuis_[None, :]
            Zn_b = np.hstack([Zn_s, np.ones((len(Zn_s), 1), dtype=np.float64)])
            Zt = Zt - Zn_b @ self.W_nuis_
        return Zt

    def fit(
        self,
        X_anchor: np.ndarray,
        X_target_modality: np.ndarray,
        *,
        groups: Optional[Sequence[Any]] = None,
        Z_target_nuisance: Optional[np.ndarray] = None,
    ) -> "CrossModalReconciler":
        Xa = np.atleast_2d(np.asarray(X_anchor, dtype=np.float64))
        Xt = np.atleast_2d(np.asarray(X_target_modality, dtype=np.float64))
        n, da = Xa.shape
        dt = Xt.shape[1]
        self.anchor_n_ = max(n, 1)

        Za_all, mu_a, sd_a, _ = _standardize(Xa)
        Zt_raw, mu_t, sd_t, _ = _standardize(Xt)
        self.mu_a_, self.sd_a_ = mu_a, sd_a
        self.mu_t_, self.sd_t_ = mu_t, sd_t

        # 1. Optional target-modality nuisance residualization (strictly fit on overlap training rows!)
        if Z_target_nuisance is not None:
            Zn = np.atleast_2d(np.asarray(Z_target_nuisance, dtype=np.float64))
            Zn_s, mu_n, sd_n, _ = _standardize(Zn)
            self.mu_nuis_, self.sd_nuis_ = mu_n, sd_n
            Zn_b = np.hstack([Zn_s, np.ones((n, 1), dtype=np.float64)])
            reg_n = np.eye(Zn_b.shape[1], dtype=np.float64) * 1.0
            reg_n[-1, -1] = 1e-6
            self.W_nuis_ = np.linalg.solve(Zn_b.T @ Zn_b + reg_n, Zn_b.T @ Zt_raw)
            Zt = Zt_raw - Zn_b @ self.W_nuis_
            # Re-standardize clean residual target so variance == 1.0 per dim
            sd_res = np.where(Zt.std(axis=0) > 1e-8, Zt.std(axis=0), 1.0)
            Zt = Zt / sd_res[None, :]
            self.sd_t_ = sd_t * sd_res
            self.W_nuis_ = self.W_nuis_ / sd_res[None, :]
            nuis_removed = True
        else:
            self.W_nuis_ = None
            Zt = Zt_raw
            nuis_removed = False

        # 2. Optional TopologicalPeeler denoising on high-dim anchors (only keeps manifold dims when >=2 survive!)
        anchor_mask = np.ones(da, dtype=bool)
        if self.use_topological_peeler and da >= 12 and n >= 24:
            tp = TopologicalPeeler(alpha=self.peeler_alpha, audit_each_topology=False, gate="bh_fdr").fit(Za_all)
            if tp.mask_ is not None and tp.report_ is not None and tp.report_.n_kept >= 2:
                anchor_mask = tp.mask_.copy()
        self.anchor_mask_ = anchor_mask
        Za = Za_all[:, anchor_mask]
        d_use = Za.shape[1]

        # Anchor precision matrix for Mahalanobis OOD leverage scaling
        cov_a = (Za.T @ Za) / max(n - 1, 1) + 0.15 * np.eye(d_use, dtype=np.float64)
        self.inv_cov_anchor_ = np.linalg.inv(cov_a)

        # 3. Group-disjoint OOF CV ridge selection (zero protein leakage!)
        folds = self._group_folds(n, groups, self.n_folds, self.seed)
        Za_b = np.hstack([Za, np.ones((n, 1), dtype=np.float64)])
        I_reg = np.eye(d_use + 1, dtype=np.float64)
        I_reg[-1, -1] = 1e-6

        best_alpha = self.alpha_grid[0]
        best_oof_mse = float("inf")
        best_oof_pred = np.zeros_like(Zt)

        for alpha in self.alpha_grid:
            oof_p = np.zeros_like(Zt)
            for tr_idx, va_idx in folds:
                A_tr, Y_tr = Za_b[tr_idx], Zt[tr_idx]
                W_f = np.linalg.solve(A_tr.T @ A_tr + alpha * I_reg, A_tr.T @ Y_tr)
                oof_p[va_idx] = Za_b[va_idx] @ W_f
            mse_tot = float(np.mean((Zt - oof_p) ** 2))
            if mse_tot < best_oof_mse:
                best_oof_mse = mse_tot
                best_alpha = alpha
                best_oof_pred = oof_p

        # Per-dimension OOF R^2 and residual variance
        ss_tot = np.maximum(np.sum((Zt - Zt.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-12)
        ss_res = np.sum((Zt - best_oof_pred) ** 2, axis=0)
        oof_r2 = 1.0 - ss_res / ss_tot
        oof_var = np.maximum(np.mean((Zt - best_oof_pred) ** 2, axis=0), 1e-4)

        accepted = [int(j) for j in range(dt) if float(oof_r2[j]) >= self.min_oof_r2]
        self.accepted_dims_ = accepted
        self.oof_r2_ = oof_r2
        self.oof_resid_var_ = oof_var
        self.gigo_rejected_ = (len(accepted) == 0)

        if self.gigo_rejected_:
            self.W_bridge_ = np.zeros((d_use + 1, dt), dtype=np.float64)
        else:
            W_full = np.linalg.solve(Za_b.T @ Za_b + best_alpha * I_reg, Za_b.T @ Zt)
            # Zero out unbridgeable (GIGO-rejected) dimensions cleanly!
            for j in range(dt):
                if j not in accepted:
                    W_full[:, j] = 0.0
            self.W_bridge_ = W_full

        self.report_ = CrossModalBridgeReport(
            n_overlap_samples=n,
            anchor_dim=da,
            anchor_kept_dim=d_use,
            target_modality_dim=dt,
            target_nuisance_removed=nuis_removed,
            oof_r2_per_dim=[round(float(v), 4) for v in oof_r2],
            mean_oof_r2=round(float(np.mean(oof_r2[accepted])) if accepted else float(np.max(oof_r2)), 4),
            accepted_target_dims=accepted,
            gigo_bridge_rejected=self.gigo_rejected_,
            selected_ridge_alpha=best_alpha,
        )
        return self

    def predict_bridge_with_precision(
        self,
        X_anchor: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predicts standardized reconciled target-modality coordinates `Z_hat` AND per-sample,
        per-dim Kantorovich precision weights `alpha_mat in [0, 1]` that shrink smoothly to 0
        under OOD leverage or GIGO rejection!"""
        if (
            self.mu_a_ is None
            or self.sd_a_ is None
            or self.anchor_mask_ is None
            or self.W_bridge_ is None
            or self.inv_cov_anchor_ is None
            or self.oof_resid_var_ is None
        ):
            raise RuntimeError("Call fit() first")
        Xa = np.atleast_2d(np.asarray(X_anchor, dtype=np.float64))
        n = len(Xa)
        dt = self.W_bridge_.shape[1]
        if self.gigo_rejected_:
            return np.zeros((n, dt), dtype=np.float64), np.zeros((n, dt), dtype=np.float64)

        Za_all = (Xa - self.mu_a_[None, :]) / self.sd_a_[None, :]
        Za = Za_all[:, self.anchor_mask_]
        d_use = max(Za.shape[1], 1)
        Za_b = np.hstack([Za, np.ones((n, 1), dtype=np.float64)])
        Z_hat = Za_b @ self.W_bridge_

        # Exact OOD Mahalanobis leverage multiplier: `1 + (d_maha^2 / d_use)^2`
        # In-distribution (d_maha^2 ~ d_use): inflation ~ 1x. Far-OOD (d_maha^2 >> d_use): V_bridge explodes -> alpha -> 0!
        maha_sq = np.sum((Za @ self.inv_cov_anchor_) * Za, axis=1)
        ood_excess = np.maximum(0.0, (maha_sq / float(d_use)) - 1.5)
        ood_var_inflate = 1.0 + 0.5 * (ood_excess ** 2)

        alpha_mat = np.zeros((n, dt), dtype=np.float64)
        for j in self.accepted_dims_:
            # Prior signal variance in standardized clean target units is 1.0;
            # bridge error variance is oof_resid_var_[j] * ood_var_inflate.
            v_br = float(self.oof_resid_var_[j]) * ood_var_inflate
            # Kantorovich optimal precision: V_signal / (V_signal + V_bridge)
            # Here V_signal = max(0, 1 - oof_resid_var_[j]) = OOF explained signal variance!
            v_sig = max(0.0, 1.0 - float(self.oof_resid_var_[j]))
            alpha_mat[:, j] = np.array([kantorovich_optimal_alpha(v_sig, float(vb)) for vb in v_br], dtype=np.float64)

        return Z_hat, alpha_mat


class ModalityFeatureInjector:
    """Injects reconciled cross-modal features (e.g., NMR site dynamics into DMS / structure space)
    with exact Kantorovich precision shrinkage and explicit observation/precision indicators.

    - When real target modality `X_target_obs` is available (`obs_mask[i] == True`):
      uses nuisance-cleaned true measurement with precision `1.0`.
    - When target modality is missing (`obs_mask[i] == False` or `None`):
      injects `alpha(x_i) * Z_hat(x_i)` (smoothly shrunk to 0 under OOD leverage or GIGO!).
    """

    def __init__(self, reconciler: CrossModalReconciler) -> None:
        self.reconciler = reconciler

    def inject(
        self,
        X_anchor: np.ndarray,
        X_target_obs: Optional[np.ndarray] = None,
        *,
        obs_mask: Optional[np.ndarray] = None,
        Z_target_nuisance: Optional[np.ndarray] = None,
        append_precision_summary: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns `(X_fused, mean_precision_per_sample)` where `X_fused` concatenates
        standardized `X_anchor`, precision-weighted reconciled modality features, and
        (optionally) the per-sample modality precision weight in `[0, 1]`."""
        Xa = np.atleast_2d(np.asarray(X_anchor, dtype=np.float64))
        n = len(Xa)
        if self.reconciler.mu_a_ is None or self.reconciler.sd_a_ is None:
            raise RuntimeError("Reconciler must be fitted first")
        Za = (Xa - self.reconciler.mu_a_[None, :]) / self.reconciler.sd_a_[None, :]

        Z_hat, alpha_mat = self.reconciler.predict_bridge_with_precision(Xa)
        dt = Z_hat.shape[1]
        Z_inj = alpha_mat * Z_hat
        prec_row = np.mean(alpha_mat[:, self.reconciler.accepted_dims_], axis=1) if self.reconciler.accepted_dims_ else np.zeros(n)

        if X_target_obs is not None:
            Xt = np.atleast_2d(np.asarray(X_target_obs, dtype=np.float64))
            if obs_mask is None:
                mask = np.all(np.isfinite(Xt), axis=1)
            else:
                mask = np.asarray(obs_mask, dtype=bool).ravel()
            if np.any(mask):
                Zn_sub = None if Z_target_nuisance is None else np.atleast_2d(np.asarray(Z_target_nuisance, dtype=np.float64))[mask]
                Zt_clean = self.reconciler.clean_target_nuisance(Xt[mask], Z_nuisance=Zn_sub)
                Z_inj[mask] = Zt_clean
                prec_row[mask] = 1.0

        cols = [Za]
        if not self.reconciler.gigo_rejected_ or (X_target_obs is not None and obs_mask is not None and np.any(obs_mask)):
            cols.append(Z_inj)
        else:
            cols.append(np.zeros((n, dt), dtype=np.float64))
        if append_precision_summary:
            cols.append(prec_row[:, None])
        return np.hstack(cols), prec_row


# ==============================================================================
# 4. HASA EXTERNAL EKI PILLAR FACTORY (ZERO-LEAKAGE TIER-0 GATED)
# ==============================================================================
def build_cross_modal_pillar(
    X_anchor_train: np.ndarray,
    y_train: np.ndarray,
    X_anchor_screen: np.ndarray,
    y_screen: np.ndarray,
    *,
    X_target_obs_train: Optional[np.ndarray] = None,
    obs_mask_train: Optional[np.ndarray] = None,
    groups_train: Optional[Sequence[Any]] = None,
    Z_target_nuisance_train: Optional[np.ndarray] = None,
    X_target_obs_screen: Optional[np.ndarray] = None,
    obs_mask_screen: Optional[np.ndarray] = None,
    name: str = "CrossModal_Reconciled_Pillar",
    alpha_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    min_oof_bridge_r2: float = 0.08,
    min_screen_r2: float = 0.03,
    seed: int = 42,
) -> Tuple[ExternalEKIPillar, CrossModalReconciler, ModalityFeatureInjector]:
    """Builds a zero-leakage `ExternalEKIPillar` for `HASAOrchestrator` that reconciles a
    sparse/auxiliary modality (e.g., NMR on a subset of training proteins) onto anchor features
    (e.g., DMS/structure), injects it with Kantorovich precision shrinkage when missing on
    new/OOD proteins, and abstains cleanly if the bridge fails GIGO!"""
    Xa_tr = np.atleast_2d(np.asarray(X_anchor_train, dtype=np.float64))
    y_tr = np.asarray(y_train, dtype=np.float64).ravel()
    Xa_sc = np.atleast_2d(np.asarray(X_anchor_screen, dtype=np.float64))
    y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
    y_mean = float(np.mean(y_tr))

    reconciler = CrossModalReconciler(min_oof_r2=min_oof_bridge_r2, seed=seed)
    if X_target_obs_train is None:
        # No auxiliary modality supplied -> safe constant abstention
        reconciler.gigo_rejected_ = True
        injector = ModalityFeatureInjector(reconciler)
        pil = ExternalEKIPillar(
            name=name,
            predictor_fn=lambda X_in, m=y_mean: np.full(len(np.atleast_2d(X_in)), m, dtype=np.float64),
            n_params=1,
            struct_bits=2.0,
            provenance={"gigo_bridge_rejected": True, "reason": "no_target_modality"},
        )
        return pil, reconciler, injector

    Xt_tr = np.atleast_2d(np.asarray(X_target_obs_train, dtype=np.float64))
    mask_tr = np.all(np.isfinite(Xt_tr), axis=1) if obs_mask_train is None else np.asarray(obs_mask_train, dtype=bool).ravel()
    if int(np.sum(mask_tr)) < 8:
        reconciler.gigo_rejected_ = True
        injector = ModalityFeatureInjector(reconciler)
        pil = ExternalEKIPillar(
            name=name,
            predictor_fn=lambda X_in, m=y_mean: np.full(len(np.atleast_2d(X_in)), m, dtype=np.float64),
            n_params=1,
            struct_bits=2.0,
            provenance={"gigo_bridge_rejected": True, "reason": "insufficient_overlap"},
        )
        return pil, reconciler, injector

    g_ov = None if groups_train is None else np.asarray(groups_train)[mask_tr]
    Zn_ov = None if Z_target_nuisance_train is None else np.atleast_2d(np.asarray(Z_target_nuisance_train, dtype=np.float64))[mask_tr]
    reconciler.fit(Xa_tr[mask_tr], Xt_tr[mask_tr], groups=g_ov, Z_target_nuisance=Zn_ov)
    injector = ModalityFeatureInjector(reconciler)

    if reconciler.gigo_rejected_:
        pil = ExternalEKIPillar(
            name=name,
            predictor_fn=lambda X_in, m=y_mean: np.full(len(np.atleast_2d(X_in)), m, dtype=np.float64),
            n_params=1,
            struct_bits=2.0,
            provenance={"gigo_bridge_rejected": True, "bridge_report": reconciler.report_.to_dict() if reconciler.report_ else {}},
        )
        return pil, reconciler, injector

    # Build fused design matrices with modality-balanced training weights (observed vs. imputed)
    Phi_tr_raw, _ = injector.inject(
        Xa_tr, Xt_tr, obs_mask=mask_tr, Z_target_nuisance=Z_target_nuisance_train, append_precision_summary=True
    )
    Phi_sc_raw, _ = injector.inject(
        Xa_sc, X_target_obs_screen, obs_mask=obs_mask_screen, append_precision_summary=True
    )
    Phi_tr = np.hstack([Phi_tr_raw, np.ones((len(Phi_tr_raw), 1), dtype=np.float64)])
    Phi_sc = np.hstack([Phi_sc_raw, np.ones((len(Phi_sc_raw), 1), dtype=np.float64)])
    p_dim = Phi_tr.shape[1]

    # Balance observed-modality rows vs. missing-modality rows cleanly
    w_bal = compute_modality_balanced_weights(mask_tr.astype(int), max_weight_ratio=5.0)
    W_tr = Phi_tr.T * w_bal[None, :]
    G_tr = W_tr @ Phi_tr
    rhs_tr = W_tr @ y_tr

    null_mse = float(np.mean((y_sc - y_mean) ** 2))
    best_mse = null_mse * (1.0 - float(min_screen_r2))
    best_w: Optional[np.ndarray] = None
    best_alpha = float("inf")
    I_reg = np.eye(p_dim, dtype=np.float64)
    I_reg[-1, -1] = 1e-8

    for a in alpha_grid:
        w = np.linalg.solve(G_tr + float(a) * I_reg, rhs_tr)
        mse_sc = float(np.mean((y_sc - Phi_sc @ w) ** 2))
        if mse_sc < best_mse:
            best_mse = mse_sc
            best_w = w
            best_alpha = float(a)

    if best_w is None:
        pil = ExternalEKIPillar(
            name=name,
            predictor_fn=lambda X_in, m=y_mean: np.full(len(np.atleast_2d(X_in)), m, dtype=np.float64),
            n_params=1,
            struct_bits=2.0,
            provenance={"gigo_bridge_rejected": False, "screen_abstained": True},
        )
        return pil, reconciler, injector

    w_frozen = best_w.copy()

    def _predict_anchor_only(X_in: np.ndarray) -> np.ndarray:
        Phi_in, _ = injector.inject(X_in, X_target_obs=None, append_precision_summary=True)
        Phi_b = np.hstack([Phi_in, np.ones((len(Phi_in), 1), dtype=np.float64)])
        return Phi_b @ w_frozen

    pil = ExternalEKIPillar(
        name=name,
        predictor_fn=_predict_anchor_only,
        n_params=int(p_dim),
        struct_bits=float(4.0 * len(reconciler.accepted_dims_) + 4.0 * Xa_tr.shape[1]),
        provenance={
            "gigo_bridge_rejected": False,
            "bridge_report": reconciler.report_.to_dict() if reconciler.report_ else {},
            "selected_ridge_alpha": best_alpha,
        },
    )
    return pil, reconciler, injector


# ==============================================================================
# 5. SEPARATE-CHANNEL ARCHITECTURE (`ModalityChannel` + `MultiChannelCrossModalRouter`)
# ==============================================================================
@dataclass
class ModalityChannel:
    """One native-granularity data channel (e.g., per-site Anchor, per-site NMR, per-mutation DMS).

    Keeps each modality at its true statistical unit (never duplicating per-site NMR 19x onto
    DMS mutation rows) while linking channels cleanly through `(entity_ids, site_ids)` keys!
    """

    name: str
    X: np.ndarray
    entity_ids: Sequence[Any]
    site_ids: Sequence[Any]
    y: Optional[np.ndarray] = None
    nuisance: Optional[np.ndarray] = None
    feature_names: Optional[List[str]] = None

    def keys(self) -> List[Tuple[Any, Any]]:
        return list(zip(self.entity_ids, self.site_ids))


class MultiChannelCrossModalRouter:
    """Routes separate native-granularity channels (`Anchor`, `NMR`, `DMS`, ...) through a shared
    `(entity_id, site_id)` physical site-context interface.

    - Trains each auxiliary channel's `CrossModalReconciler` on ALL unique overlapping sites
      between `anchor_channel` and that auxiliary channel (so unpaired NMR-only proteins still
      contribute cleanly without ever touching DMS!).
    - Runs automatic OOD diagnostics (`detect_cross_modal_ood`) between every channel's anchors.
    - Injects reconciled, nuisance-cleaned, Kantorovich precision-shrunk site context into any
      target channel (e.g. per-mutation DMS) on demand!
    """

    def __init__(
        self,
        *,
        min_oof_bridge_r2: float = 0.08,
        use_topological_peeler: bool = True,
        seed: int = 42,
    ) -> None:
        self.min_oof_bridge_r2 = float(min_oof_bridge_r2)
        self.use_topological_peeler = bool(use_topological_peeler)
        self.seed = int(seed)

        self.anchor_map_: Dict[Tuple[Any, Any], np.ndarray] = {}
        self.anchor_dim_: int = 0
        self.aux_obs_maps_: Dict[str, Dict[Tuple[Any, Any], Tuple[np.ndarray, Optional[np.ndarray]]]] = {}
        self.reconcilers_: Dict[str, CrossModalReconciler] = {}
        self.injectors_: Dict[str, ModalityFeatureInjector] = {}
        self.ood_audits_: Dict[str, OODModalityReport] = {}

    def fit(
        self,
        anchor_channel: ModalityChannel,
        auxiliary_channels: Sequence[ModalityChannel],
    ) -> "MultiChannelCrossModalRouter":
        Xa = np.atleast_2d(np.asarray(anchor_channel.X, dtype=np.float64))
        self.anchor_dim_ = Xa.shape[1]
        self.anchor_map_ = {}
        for idx, k in enumerate(anchor_channel.keys()):
            if k not in self.anchor_map_:
                self.anchor_map_[k] = Xa[idx]

        self.aux_obs_maps_ = {}
        self.reconcilers_ = {}
        self.injectors_ = {}
        self.ood_audits_ = {}

        for ch in auxiliary_channels:
            X_aux = np.atleast_2d(np.asarray(ch.X, dtype=np.float64))
            Z_nuis = None if ch.nuisance is None else np.atleast_2d(np.asarray(ch.nuisance, dtype=np.float64))
            obs_map: Dict[Tuple[Any, Any], Tuple[np.ndarray, Optional[np.ndarray]]] = {}
            ov_anchor: List[np.ndarray] = []
            ov_aux: List[np.ndarray] = []
            ov_ent: List[Any] = []
            ov_nuis: List[np.ndarray] = []

            for idx, k in enumerate(ch.keys()):
                if k in obs_map:
                    continue  # deduplicate to true unique per-site statistical unit!
                row_aux = X_aux[idx]
                if not np.all(np.isfinite(row_aux)):
                    continue
                n_row = None if Z_nuis is None else Z_nuis[idx]
                obs_map[k] = (row_aux, n_row)
                if k in self.anchor_map_:
                    ov_anchor.append(self.anchor_map_[k])
                    ov_aux.append(row_aux)
                    ov_ent.append(k[0])
                    if n_row is not None:
                        ov_nuis.append(n_row)

            self.aux_obs_maps_[ch.name] = obs_map
            rec = CrossModalReconciler(
                min_oof_r2=self.min_oof_bridge_r2,
                use_topological_peeler=self.use_topological_peeler,
                seed=self.seed,
            )
            if len(ov_anchor) >= 8:
                Xa_ov = np.vstack(ov_anchor)
                Xt_ov = np.vstack(ov_aux)
                Zn_ov = np.vstack(ov_nuis) if len(ov_nuis) == len(ov_anchor) else None
                rec.fit(Xa_ov, Xt_ov, groups=ov_ent, Z_target_nuisance=Zn_ov)
                # Automatic OOD check: are this auxiliary channel's observed anchors shifted vs. full anchor pool?
                self.ood_audits_[ch.name] = detect_cross_modal_ood(Xa, Xa_ov, seed=self.seed)
            else:
                rec.gigo_rejected_ = True
            self.reconcilers_[ch.name] = rec
            self.injectors_[ch.name] = ModalityFeatureInjector(rec)

        return self

    def build_site_context_for_channel(
        self,
        target_channel: ModalityChannel,
        *,
        anchor_override: Optional[np.ndarray] = None,
        use_observed_aux: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Builds reconciled site-context features for every row in `target_channel` (e.g. per-mutation DMS),
        combining anchor features + precision-shrunk auxiliary modality injections (using true observed
        cleaned NMR when present on that `(entity, site)` key, and Kantorovich-shrunk bridge otherwise!)."""
        keys = target_channel.keys()
        n = len(keys)
        if anchor_override is not None:
            Xa = np.atleast_2d(np.asarray(anchor_override, dtype=np.float64))
        else:
            Xa = np.zeros((n, self.anchor_dim_), dtype=np.float64)
            for i, k in enumerate(keys):
                if k not in self.anchor_map_:
                    raise KeyError(f"Key {k!r} not found in anchor_channel (pass anchor_override for unseen sites)")
                Xa[i] = self.anchor_map_[k]

        blocks = [Xa]
        prec_map: Dict[str, np.ndarray] = {}
        for name, inj in self.injectors_.items():
            rec = self.reconcilers_[name]
            obs_map = self.aux_obs_maps_.get(name, {})
            if rec.gigo_rejected_ and not use_observed_aux:
                prec_map[name] = np.zeros(n, dtype=np.float64)
                continue
            dt = rec.W_bridge_.shape[1] if rec.W_bridge_ is not None else 0
            if dt == 0:
                prec_map[name] = np.zeros(n, dtype=np.float64)
                continue
            obs_mat = np.full((n, dt), np.nan, dtype=np.float64)
            obs_mask = np.zeros(n, dtype=bool)
            nuis_list: List[Optional[np.ndarray]] = []
            has_nuis = False
            if use_observed_aux:
                for i, k in enumerate(keys):
                    if k in obs_map:
                        obs_mat[i] = obs_map[k][0]
                        obs_mask[i] = True
                        if obs_map[k][1] is not None:
                            has_nuis = True
                        nuis_list.append(obs_map[k][1])
                    else:
                        nuis_list.append(None)
            Zn_arr = None
            if has_nuis and np.any(obs_mask):
                n_dim = next(len(v) for v in nuis_list if v is not None)
                Zn_arr = np.zeros((n, n_dim), dtype=np.float64)
                for i, v in enumerate(nuis_list):
                    if v is not None:
                        Zn_arr[i] = v

            fused_i, prec_i = inj.inject(
                Xa,
                obs_mat if np.any(obs_mask) else None,
                obs_mask=obs_mask if np.any(obs_mask) else None,
                Z_target_nuisance=Zn_arr,
                append_precision_summary=True,
            )
            # Extract only the injected modality + precision columns (avoid repeating Xa per auxiliary channel)
            blocks.append(fused_i[:, self.anchor_dim_ :])
            prec_map[name] = prec_i

        return np.hstack(blocks), prec_map


# ==============================================================================
# 6. FULL-MODEL RECONCILIATION & MERGING WITH STABILIZING DATA
# ==============================================================================
@dataclass
class ModelMergeReport:
    """Audit report for full-model reconciliation & merging on stabilizing data."""

    mode: str  # "same_target" | "cross_modal_residual"
    model_names: List[str]
    model_weights: Dict[str, float]
    rejected_models: List[str]
    oof_individual_r2: Dict[str, float]
    oof_merged_r2: float
    used_unlabeled_stabilizer: bool
    used_local_gating: bool
    used_neural_stabilizer: bool
    gigo_fallback_to_primary: bool
    stabilizer_disagreement_std: float
    stabilizer_kind: str = "none"  # "none" | "schwartz" | "rkhs" | "schwartz+rkhs"
    stabilizer_top_terms: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _schwartz_poly2_basis(
    Z: np.ndarray,
    inv_cov: np.ndarray,
    *,
    tau: float = 2.0,
    max_cross_dim: int = 16,
) -> Tuple[np.ndarray, List[str]]:
    """Deterministic Schwartz-space degree-2 Hermite-Gaussian basis:
        phi_ii(z) = (z_i^2 - 1) * exp(-r^2 / (2 * tau * d))
        phi_ij(z) = (z_i * z_j) * exp(-r^2 / (2 * tau * d))   (i < j, for d <= max_cross_dim)
        phi_rad(z) = exp(-r^2 / (2 * d)) * exp(-r^2 / (2 * tau * d))
    Every basis function is strictly in S(R^d) (decays super-exponentially to 0 as ||z|| -> inf),
    strictly even (orthogonal to odd linear functions by parity), zero-RNG deterministic,
    and directly readable as symbolic physical interaction terms.
    """
    n, d = Z.shape
    d_safe = max(d, 1)
    r2 = np.sum((Z @ inv_cov) * Z, axis=1)
    env = np.exp(-r2 / (2.0 * float(tau) * d_safe))[:, None]
    cols: List[np.ndarray] = []
    names: List[str] = []
    for i in range(d):
        cols.append(Z[:, i] ** 2 - 1.0)
        names.append(f"(z{i}^2-1)*env")
    if d <= max_cross_dim:
        for i in range(d):
            for j in range(i + 1, d):
                cols.append(Z[:, i] * Z[:, j])
                names.append(f"z{i}*z{j}*env")
    cols.append(np.exp(-0.5 * r2 / d_safe))
    names.append("radial_bump*env")
    return np.column_stack(cols) * env, names


def _mahalanobis_rbf_kernel(
    A: np.ndarray,
    B: np.ndarray,
    L_inv_cov: np.ndarray,
    ell_scale: float,
) -> np.ndarray:
    """Analytic Mahalanobis-whitened RBF kernel (exact deterministic h -> inf kernel limit):
        k(a, b) = exp(-||L^T (a - b)||^2 / (2 * d * ell_scale^2))
    Strictly bounded in (0, 1] and vanishes super-exponentially to 0 far OOD.
    """
    d_safe = max(A.shape[1], 1)
    Aw = A @ L_inv_cov
    Bw = B @ L_inv_cov
    na = np.sum(Aw ** 2, axis=1, keepdims=True)
    nb = np.sum(Bw ** 2, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, na + nb - 2.0 * (Aw @ Bw.T))
    return np.exp(-d2 / (2.0 * d_safe * (float(ell_scale) ** 2)))


class ReconciledModel:
    """Callable reconciled model produced by `merge_cross_modal_models(...)`."""

    def __init__(
        self,
        *,
        predict_fn: Any,
        uncertainty_fn: Any,
        report: ModelMergeReport,
    ) -> None:
        self._predict_fn = predict_fn
        self._uncertainty_fn = uncertainty_fn
        self.report_ = report

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._predict_fn(X), dtype=np.float64).ravel()

    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu = self.predict(X)
        sd = np.asarray(self._uncertainty_fn(X), dtype=np.float64).ravel()
        return mu, sd

    def to_eki_pillar(self, name: Optional[str] = None) -> ExternalEKIPillar:
        """Wraps this reconciled full model directly as an `ExternalEKIPillar` for `HASAOrchestrator`."""
        p_name = name or f"Reconciled_{self.report_.mode}"
        return ExternalEKIPillar(
            name=p_name,
            predictor_fn=self.predict,
            sigma_fn=lambda X_in: self.predict_with_uncertainty(X_in)[1],
            n_params=max(2, len(self.report_.model_names) * 2),
            struct_bits=float(6.0 * max(1, len(self.report_.model_names))),
            provenance=self.report_.to_dict(),
        )


def merge_cross_modal_models(
    models: Dict[str, Any],
    X_stab: np.ndarray,
    y_stab: np.ndarray,
    *,
    groups_stab: Optional[Sequence[Any]] = None,
    X_unlab_stab: Optional[np.ndarray] = None,
    mode: str = "same_target",
    primary_model_name: Optional[str] = None,
    unlabeled_stab_weight: float = 0.25,
    enable_local_gating: bool = True,
    enable_neural_stabilizer: bool = True,
    neural_hidden_dim: int = 24,
    min_oof_gain_r2: float = 0.01,
    n_folds: int = 4,
    seed: int = 42,
) -> ReconciledModel:
    """Reconciles and merges FULL pre-trained models across OOD regimes or modalities using
    a labeled stabilizing dataset `(X_stab, y_stab)` + optional unlabeled stabilizing manifold
    `X_unlab_stab` (preventing OOD extrapolation drift!).

    Supports two modes:
      1. `mode="same_target"` — merges multiple full models `f_m(X) -> y` trained on different
         assays/regimes (e.g., MegaScale DMS model + Domainome model + NMR-ddG model):
           - Group-disjoint OOF affine calibration `(a_m, b_m)` removes assay scale/offset shifts.
           - Rejects inverted / anti-correlated / pure-noise decoy models (`weight = 0.0`).
           - Solves Gol'shtein–Tret'yakov proximal-stabilized non-negative Kantorovich weights
             anchored by consensus agreement on `X_unlab_stab`.
           - Optional Dudkin–Ershov local regime gating (`enable_local_gating=True`) lets each
             model dominate where its local residual is smaller, adopted ONLY if it strictly
             beats global merge OOF MSE on `groups_stab`!
      2. `mode="cross_modal_residual"` — reconciles one or more full auxiliary-modality models
         (e.g., full NMR dynamics model `model_nmr(X) -> [S^2, dCS]`) onto a primary model
         (`primary_model_name`, e.g., `model_dms(X) -> ddG`):
           - Evaluates auxiliary full models on `X_stab` to get cross-modal latent predictions `Z`.
           - Fits a group-disjoint OOF ridge residual bridge `Z -> (y_stab - f_primary(X_stab))`
             with Gol'shtein–Tret'yakov unlabeled OOD anchor stabilization + Mahalanobis precision
             shrinkage (smoothly returning to exact `f_primary(X)` far OOD or under GIGO!).
    """
    if not models:
        raise ValueError("models dict must be non-empty")
    Xs = np.atleast_2d(np.asarray(X_stab, dtype=np.float64))
    ys = np.asarray(y_stab, dtype=np.float64).ravel()
    n = len(ys)
    Xu = None if X_unlab_stab is None else np.atleast_2d(np.asarray(X_unlab_stab, dtype=np.float64))
    names = list(models.keys())

    def _call_model(m: Any, X_in: np.ndarray) -> np.ndarray:
        out = m.predict(X_in) if hasattr(m, "predict") else m(X_in)
        if not isinstance(out, np.ndarray) and hasattr(out, "mean") and not callable(out.mean):
            out = out.mean
        return np.asarray(out, dtype=np.float64)

    folds = CrossModalReconciler._group_folds(n, groups_stab, n_folds, seed)
    var_y = max(float(np.var(ys)), 1e-12)

    if mode == "cross_modal_residual":
        p_name = primary_model_name if (primary_model_name in models) else names[0]
        aux_names = [nm for nm in names if nm != p_name]
        p_model = models[p_name]
        p_stab = _call_model(p_model, Xs).ravel()
        resid_s = ys - p_stab
        r2_primary = float(1.0 - np.mean(resid_s ** 2) / var_y)

        if not aux_names:
            rep = ModelMergeReport(
                mode=mode, model_names=names, model_weights={p_name: 1.0}, rejected_models=[],
                oof_individual_r2={p_name: round(r2_primary, 4)}, oof_merged_r2=round(r2_primary, 4),
                used_unlabeled_stabilizer=(Xu is not None), used_local_gating=False,
                used_neural_stabilizer=False, gigo_fallback_to_primary=True, stabilizer_disagreement_std=0.0,
            )
            return ReconciledModel(
                predict_fn=lambda X_in: _call_model(p_model, X_in).ravel(),
                uncertainty_fn=lambda X_in: np.full(len(np.atleast_2d(X_in)), float(np.std(resid_s))),
                report=rep,
            )

        # Evaluate full auxiliary models on labeled stabilizing data & unlabeled stabilizing manifold
        Z_blocks_s: List[np.ndarray] = []
        Z_blocks_u: List[np.ndarray] = []
        for nm in aux_names:
            zm = _call_model(models[nm], Xs)
            if zm.ndim == 1:
                zm = zm[:, None]
            Z_blocks_s.append(zm)
            if Xu is not None:
                zmu = _call_model(models[nm], Xu)
                if zmu.ndim == 1:
                    zmu = zmu[:, None]
                Z_blocks_u.append(zmu)

        Z_s = np.hstack(Z_blocks_s)
        mu_z = Z_s.mean(axis=0)
        sd_z = np.where(Z_s.std(axis=0) > 1e-8, Z_s.std(axis=0), 1.0)
        Zs_std = (Z_s - mu_z[None, :]) / sd_z[None, :]
        dz = Zs_std.shape[1]
        cov_z = (Zs_std.T @ Zs_std) / max(n - 1, 1) + 0.15 * np.eye(dz)
        inv_cov_z = np.linalg.inv(cov_z)

        # Unlabeled stabilizing penalty: ONLY anchor excess far-OOD points (m2/dz > 2.5) so in-distribution
        # residual signal is never over-shrunk while far-OOD extrapolation is strictly stabilized!
        H_unlab = np.zeros((dz + 1, dz + 1), dtype=np.float64)
        if Xu is not None and Z_blocks_u:
            Z_u = np.hstack(Z_blocks_u)
            Zu_std = (Z_u - mu_z[None, :]) / sd_z[None, :]
            Zu_b = np.hstack([Zu_std, np.ones((len(Zu_std), 1))])
            m2_u = np.sum((Zu_std @ inv_cov_z) * Zu_std, axis=1)
            w_u = np.minimum(2.0, np.maximum(0.0, m2_u / max(dz, 1) - 2.5))
            if float(np.sum(w_u)) > 1e-9:
                H_unlab = (float(unlabeled_stab_weight) * 0.25 * (n / max(len(Zu_std), 1))) * ((Zu_b.T * w_u[None, :]) @ Zu_b)

        Zs_b = np.hstack([Zs_std, np.ones((n, 1), dtype=np.float64)])
        I_reg = np.eye(dz + 1, dtype=np.float64)
        I_reg[-1, -1] = 1e-6

        # Strict OOF primary-only intercept baseline: prevents a global offset/bias in `primary`
        # from masquerading as auxiliary-modality signal under an F03 pure-noise auxiliary!
        oof_b0 = np.zeros(n, dtype=np.float64)
        for tr_i, va_i in folds:
            oof_b0[va_i] = float(np.mean(resid_s[tr_i]))
        mse_raw_primary = float(np.mean(resid_s ** 2))
        mse_b0_oof = float(np.mean((resid_s - oof_b0) ** 2))
        # Auxiliary modality must strictly beat BOTH raw primary AND intercept-only OOF recalibration!
        mse_baseline = min(mse_raw_primary, mse_b0_oof)
        r2_baseline = float(1.0 - mse_baseline / var_y)

        best_alpha = 10.0
        best_oof_mse = mse_baseline
        best_oof_corr = oof_b0.copy() if mse_b0_oof < mse_raw_primary else np.zeros(n, dtype=np.float64)
        for alpha in (0.5, 2.0, 10.0, 50.0, 200.0):
            oof_c = np.zeros(n, dtype=np.float64)
            for tr_i, va_i in folds:
                A = Zs_b[tr_i].T @ Zs_b[tr_i] + alpha * I_reg + H_unlab
                wf = np.linalg.solve(A, Zs_b[tr_i].T @ resid_s[tr_i])
                oof_c[va_i] = Zs_b[va_i] @ wf
            mse = float(np.mean((resid_s - oof_c) ** 2))
            if mse < best_oof_mse:
                best_oof_mse = mse
                best_alpha = alpha
                best_oof_corr = oof_c

        r2_lin_inc_gain = float((mse_baseline - best_oof_mse) / var_y)
        use_lin_bridge = r2_lin_inc_gain >= float(min_oof_gain_r2)

        # Deterministic Two-Stage Pure-Math Nonlinear Stabilizer (replaces noisy random tanh):
        #   Stage 1 — Schwartz Hermite-Gaussian S(R^d) symbolic quadratic + radial basis
        #   Stage 2 — Analytic Mahalanobis RBF-RKHS (exact h -> inf deterministic kernel limit)
        # Both live strictly in Schwartz space (vanish super-exponentially to exact 0 far OOD),
        # carry Gol'shtein-Tret'yakov unlabeled OOD anchoring (Xu), have zero RNG variance, and
        # collapse cleanly to exact 0 whenever residual is linear or pure noise!
        use_schwartz = False
        use_rkhs = False
        tau_sch = 2.0
        w_sch: Optional[np.ndarray] = None
        rkhs_ell = 1.1
        Z_c_rk: Optional[np.ndarray] = None
        rkhs_coef: Optional[np.ndarray] = None
        L_inv_cov = np.linalg.cholesky(inv_cov_z)
        stab_top_terms: List[str] = []

        oof_total_corr = best_oof_corr.copy() if use_lin_bridge else (
            oof_b0.copy() if mse_b0_oof < mse_raw_primary else np.zeros(n, dtype=np.float64)
        )
        final_oof_mse = best_oof_mse if use_lin_bridge else mse_baseline

        if enable_neural_stabilizer and n >= 24 and neural_hidden_dim >= 4:
            # Strict linear-collapse reference: unshrunk in-fold linear OOF MSE on Zs_b.
            # Neither nonlinear stage may fire on leftover linear slope caused by H_unlab shrinkage!
            oof_lin_ref = np.zeros(n, dtype=np.float64)
            I_ref = np.eye(dz + 1, dtype=np.float64) * 1e-2
            I_ref[-1, -1] = 1e-6
            for tr_i, va_i in folds:
                w_rf = np.linalg.solve(Zs_b[tr_i].T @ Zs_b[tr_i] + I_ref, Zs_b[tr_i].T @ resid_s[tr_i])
                oof_lin_ref[va_i] = Zs_b[va_i] @ w_rf
            mse_lin_ref = min(mse_baseline, float(np.mean((resid_s - oof_lin_ref) ** 2)))

            has_unlab_nl = (Xu is not None) and bool(Z_blocks_u)
            Zu_s_nl: Optional[np.ndarray] = None
            wu_nl: Optional[np.ndarray] = None
            scale_unlab_nl = 0.0
            if has_unlab_nl:
                Z_u_nl = np.hstack(Z_blocks_u)
                Zu_s_nl = (Z_u_nl - mu_z[None, :]) / sd_z[None, :]
                m2_un = np.sum((Zu_s_nl @ inv_cov_z) * Zu_s_nl, axis=1)
                wu_nl = np.minimum(2.0, 0.05 + np.maximum(0.0, m2_un / max(dz, 1) - 2.0))
                scale_unlab_nl = float(unlabeled_stab_weight) * 0.5 * (n / max(len(Zu_s_nl), 1))

            nl_thresh = max(0.02, float(min_oof_gain_r2))
            base_oof_lin = oof_total_corr.copy()
            r_rem = resid_s - base_oof_lin
            oof_nl_accum = np.zeros(n, dtype=np.float64)

            # --- Stage 1: Schwartz Hermite-Gaussian S(R^d) symbolic quadratic + radial basis ---
            base_sch_mse = float(np.mean(r_rem ** 2))
            best_sch_mse = base_sch_mse
            best_sch_cfg: Optional[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]] = None
            best_sch_oof = np.zeros(n, dtype=np.float64)
            for tau in (1.5, 3.0):
                Phi_s, phi_names = _schwartz_poly2_basis(Zs_std, inv_cov_z, tau=tau)
                dp = Phi_s.shape[1]
                H_u_sch = np.zeros((dp, dp), dtype=np.float64)
                if has_unlab_nl and Zu_s_nl is not None and wu_nl is not None:
                    Phi_u, _ = _schwartz_poly2_basis(Zu_s_nl, inv_cov_z, tau=tau)
                    H_u_sch = scale_unlab_nl * ((Phi_u.T * wu_nl[None, :]) @ Phi_u)
                # Precompute exact fold Gram matrices G_tr = G_full - G_va once per tau!
                G_sch_full = Phi_s.T @ Phi_s
                rhs_sch_full = Phi_s.T @ r_rem
                sch_fold_gram = []
                for _, va_i in folds:
                    Pv = Phi_s[va_i]
                    sch_fold_gram.append((va_i, G_sch_full - Pv.T @ Pv + H_u_sch, rhs_sch_full - Pv.T @ r_rem[va_i]))
                I_p = np.eye(dp, dtype=np.float64)
                for a_s in (0.1, 1.0, 5.0, 20.0, 80.0):
                    oof_p = np.zeros(n, dtype=np.float64)
                    aI = a_s * I_p
                    for va_i, G_tr_u, rhs_tr in sch_fold_gram:
                        wp = np.linalg.solve(G_tr_u + aI, rhs_tr)
                        oof_p[va_i] = Phi_s[va_i] @ wp
                    mse_p = float(np.mean((r_rem - oof_p) ** 2))
                    if mse_p < best_sch_mse:
                        best_sch_mse = mse_p
                        best_sch_cfg = (tau, a_s, H_u_sch, G_sch_full, rhs_sch_full, Phi_s, phi_names)
                        best_sch_oof = oof_p

            sch_gain_rem = (base_sch_mse - best_sch_mse) / var_y
            mse_tot_sch = float(np.mean((resid_s - (base_oof_lin + best_sch_oof)) ** 2))
            sch_gain_vs_lin = (mse_lin_ref - mse_tot_sch) / var_y
            if best_sch_cfg is not None and sch_gain_rem >= nl_thresh and sch_gain_vs_lin >= nl_thresh:
                use_schwartz = True
                tau_sch, a_sch, H_u_sch, G_sch_full, rhs_sch_full, Phi_s_sch, phi_names_sch = best_sch_cfg
                w_sch = np.linalg.solve(
                    G_sch_full + a_sch * np.eye(Phi_s_sch.shape[1]) + H_u_sch,
                    rhs_sch_full,
                )
                # Extract top-3 symbolic Schwartz interaction terms by standardized contribution
                contrib = np.abs(w_sch) * np.maximum(Phi_s_sch.std(axis=0), 1e-12)
                top_idx = np.argsort(contrib)[::-1][:3]
                stab_top_terms = [
                    f"{w_sch[idx]:+.3f}*{phi_names_sch[idx]}"
                    for idx in top_idx
                    if contrib[idx] > 1e-4
                ]
                oof_nl_accum = oof_nl_accum + best_sch_oof
                r_rem = r_rem - best_sch_oof

            # --- Stage 2: Analytic Mahalanobis RBF-RKHS (deterministic h -> inf limit) ---
            # Only fires if genuinely non-linear variance remains beyond linear + Stage 1!
            base_rk_mse = float(np.mean(r_rem ** 2))
            mse_tot_before_rk = float(np.mean((resid_s - (base_oof_lin + oof_nl_accum)) ** 2))
            if (min(mse_lin_ref, mse_tot_before_rk) / var_y) >= nl_thresh:
                m_cap = min(n, max(32, min(96, int(neural_hidden_dim) * 4)))
                if n <= m_cap:
                    Z_c_cand = Zs_std
                else:
                    # Strictly deterministic radius-stratified landmarks (zero RNG)
                    r2_s = np.sum((Zs_std @ inv_cov_z) * Zs_std, axis=1)
                    order = np.argsort(r2_s, kind="mergesort")
                    idx_c = order[np.linspace(0, n - 1, m_cap, dtype=int)]
                    Z_c_cand = Zs_std[idx_c]
                m_rk = len(Z_c_cand)
                best_rk_mse = base_rk_mse
                best_rk_cfg: Optional[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
                best_rk_oof = np.zeros(n, dtype=np.float64)
                for ell in (0.7, 1.1, 1.7):
                    K_sc = _mahalanobis_rbf_kernel(Zs_std, Z_c_cand, L_inv_cov, ell)
                    K_cc = _mahalanobis_rbf_kernel(Z_c_cand, Z_c_cand, L_inv_cov, ell) + 1e-6 * np.eye(m_rk)
                    H_u_rk = np.zeros((m_rk, m_rk), dtype=np.float64)
                    if has_unlab_nl and Zu_s_nl is not None and wu_nl is not None:
                        K_uc = _mahalanobis_rbf_kernel(Zu_s_nl, Z_c_cand, L_inv_cov, ell)
                        H_u_rk = scale_unlab_nl * ((K_uc.T * wu_nl[None, :]) @ K_uc)
                    # Precompute exact fold Gram matrices G_tr = G_full - G_va once per ell (~25x speedup!)
                    G_rk_full = K_sc.T @ K_sc
                    rhs_rk_full = K_sc.T @ r_rem
                    rk_fold_gram = []
                    for _, va_i in folds:
                        Kv = K_sc[va_i]
                        rk_fold_gram.append((va_i, G_rk_full - Kv.T @ Kv + H_u_rk, rhs_rk_full - Kv.T @ r_rem[va_i]))
                    for lam_k in (0.05, 0.3, 1.5, 8.0, 30.0):
                        oof_k = np.zeros(n, dtype=np.float64)
                        lam_K = lam_k * K_cc
                        for va_i, G_tr_u, rhs_tr in rk_fold_gram:
                            ck = np.linalg.solve(G_tr_u + lam_K, rhs_tr)
                            oof_k[va_i] = K_sc[va_i] @ ck
                        mse_k = float(np.mean((r_rem - oof_k) ** 2))
                        if mse_k < best_rk_mse:
                            best_rk_mse = mse_k
                            best_rk_cfg = (ell, lam_k, G_rk_full, rhs_rk_full, K_cc, H_u_rk)
                            best_rk_oof = oof_k

                rk_gain_rem = (base_rk_mse - best_rk_mse) / var_y
                mse_tot_rk = float(np.mean((resid_s - (base_oof_lin + oof_nl_accum + best_rk_oof)) ** 2))
                rk_gain_vs_lin = (min(mse_lin_ref, mse_tot_before_rk) - mse_tot_rk) / var_y
                if best_rk_cfg is not None and rk_gain_rem >= nl_thresh and rk_gain_vs_lin >= nl_thresh:
                    use_rkhs = True
                    rkhs_ell, lam_rk, G_rk_full, rhs_rk_full, K_cc_rk, H_u_rk_f = best_rk_cfg
                    Z_c_rk = Z_c_cand
                    rkhs_coef = np.linalg.solve(
                        G_rk_full + lam_rk * K_cc_rk + H_u_rk_f,
                        rhs_rk_full,
                    )
                    oof_nl_accum = oof_nl_accum + best_rk_oof

            if use_schwartz or use_rkhs:
                oof_total_corr = base_oof_lin + oof_nl_accum
                final_oof_mse = float(np.mean((resid_s - oof_total_corr) ** 2))

        use_nl_stab = use_schwartz or use_rkhs
        if use_schwartz and use_rkhs:
            stab_kind = "schwartz+rkhs"
        elif use_schwartz:
            stab_kind = "schwartz"
        elif use_rkhs:
            stab_kind = "rkhs"
        else:
            stab_kind = "none"

        r2_merged = float(1.0 - final_oof_mse / var_y)
        r2_inc_gain = float((mse_baseline - final_oof_mse) / var_y)
        r2_gain = r2_merged - r2_primary

        if (not use_lin_bridge and not use_nl_stab) or (r2_inc_gain < float(min_oof_gain_r2)):
            # Strict GIGO guard: auxiliary full model(s) did not strictly improve OOF residual
            # beyond primary (+ intercept-only baseline) -> return exact primary model!
            rep = ModelMergeReport(
                mode=mode,
                model_names=names,
                model_weights={p_name: 1.0, **{nm: 0.0 for nm in aux_names}},
                rejected_models=list(aux_names),
                oof_individual_r2={p_name: round(r2_primary, 4)},
                oof_merged_r2=round(r2_primary, 4),
                used_unlabeled_stabilizer=(Xu is not None),
                used_local_gating=False,
                used_neural_stabilizer=False,
                gigo_fallback_to_primary=True,
                stabilizer_disagreement_std=round(float(np.std(resid_s)), 4),
                stabilizer_kind="none",
                stabilizer_top_terms=[],
            )
            return ReconciledModel(
                predict_fn=lambda X_in: _call_model(p_model, X_in).ravel(),
                uncertainty_fn=lambda X_in: np.full(len(np.atleast_2d(X_in)), float(np.std(resid_s))),
                report=rep,
            )

        if use_lin_bridge:
            w_res = np.linalg.solve(Zs_b.T @ Zs_b + best_alpha * I_reg + H_unlab, Zs_b.T @ resid_s)
        else:
            w_res = np.zeros(dz + 1, dtype=np.float64)
            if mse_b0_oof < mse_raw_primary:
                w_res[-1] = float(np.mean(resid_s))
        # Residual variance for Kantorovich OOD precision shrinkage of the linear correction
        v_sig_res = max(1e-6, float(np.var(resid_s) - final_oof_mse))
        v_err_res = max(1e-6, float(final_oof_mse))
        base_alpha_k = kantorovich_optimal_alpha(v_sig_res, v_err_res)

        def _pred_cross(X_in: np.ndarray) -> np.ndarray:
            Xa = np.atleast_2d(np.asarray(X_in, dtype=np.float64))
            base = _call_model(p_model, Xa).ravel()
            z_blks = []
            for nm in aux_names:
                zm = _call_model(models[nm], Xa)
                if zm.ndim == 1:
                    zm = zm[:, None]
                z_blks.append(zm)
            Zm = (np.hstack(z_blks) - mu_z[None, :]) / sd_z[None, :]
            Zb = np.hstack([Zm, np.ones((len(Xa), 1), dtype=np.float64)])
            # Smooth Kantorovich Mahalanobis shrinkage on the linear bridge back to primary far OOD
            m2 = np.sum((Zm @ inv_cov_z) * Zm, axis=1)
            ood_inf = 1.0 + 0.5 * (np.maximum(0.0, m2 / max(dz, 1) - 1.5) ** 2)
            shrink = np.array([kantorovich_optimal_alpha(v_sig_res, v_err_res * float(inf)) for inf in ood_inf])
            rel_shrink = shrink / max(base_alpha_k, 1e-6)
            corr = rel_shrink * (Zb @ w_res)
            # Stage 1 & Stage 2 already live strictly in Schwartz space (super-exponential decay to 0 OOD)
            if use_schwartz and w_sch is not None:
                Phi_m, _ = _schwartz_poly2_basis(Zm, inv_cov_z, tau=tau_sch)
                corr = corr + Phi_m @ w_sch
            if use_rkhs and Z_c_rk is not None and rkhs_coef is not None:
                corr = corr + _mahalanobis_rbf_kernel(Zm, Z_c_rk, L_inv_cov, rkhs_ell) @ rkhs_coef
            return base + corr

        def _unc_cross(X_in: np.ndarray) -> np.ndarray:
            Xa = np.atleast_2d(np.asarray(X_in, dtype=np.float64))
            z_blks = []
            for nm in aux_names:
                zm = _call_model(models[nm], Xa)
                if zm.ndim == 1:
                    zm = zm[:, None]
                z_blks.append(zm)
            Zm = (np.hstack(z_blks) - mu_z[None, :]) / sd_z[None, :]
            m2 = np.sum((Zm @ inv_cov_z) * Zm, axis=1)
            return np.sqrt(v_err_res * (1.0 + 0.5 * np.maximum(0.0, m2 / max(dz, 1) - 1.5) ** 2))

        rep = ModelMergeReport(
            mode=mode,
            model_names=names,
            model_weights={p_name: 1.0, **{nm: round(r2_gain / len(aux_names), 4) for nm in aux_names}},
            rejected_models=[],
            oof_individual_r2={p_name: round(r2_primary, 4)},
            oof_merged_r2=round(r2_merged, 4),
            used_unlabeled_stabilizer=(Xu is not None),
            used_local_gating=False,
            used_neural_stabilizer=use_nl_stab,
            gigo_fallback_to_primary=False,
            stabilizer_disagreement_std=round(float(np.std(oof_total_corr)), 4),
            stabilizer_kind=stab_kind,
            stabilizer_top_terms=stab_top_terms,
        )
        return ReconciledModel(predict_fn=_pred_cross, uncertainty_fn=_unc_cross, report=rep)

    # ------------------------------------------------------------------
    # MODE 2: `same_target` FULL-MODEL RECONCILIATION & STABILIZED MERGE
    # ------------------------------------------------------------------
    M = len(names)
    raw_P_s = np.column_stack([_call_model(models[nm], Xs).ravel() for nm in names])  # (n, M)
    raw_P_u = (
        np.column_stack([_call_model(models[nm], Xu).ravel() for nm in names])
        if Xu is not None
        else None
    )

    # Step 1: Group-disjoint OOF affine calibration `(a_m, b_m)` per model + inverted/noise decoy rejection!
    cal_oof = np.zeros_like(raw_P_s)
    cal_params: List[Tuple[float, float]] = []
    indiv_r2: Dict[str, float] = {}
    accepted_m: List[int] = []
    rejected_names: List[str] = []

    for m_idx, nm in enumerate(names):
        pm = raw_P_s[:, m_idx]
        oof_m = np.zeros(n, dtype=np.float64)
        pos_slope_folds = 0
        for tr_i, va_i in folds:
            px, py = pm[tr_i], ys[tr_i]
            vx = float(np.var(px))
            if vx < 1e-12:
                a_f, b_f = 0.0, float(np.mean(py))
            else:
                a_f = float(np.cov(px, py, ddof=0)[0, 1] / (vx + 1e-8))
                b_f = float(np.mean(py) - a_f * np.mean(px))
            if a_f > 0.0:
                pos_slope_folds += 1
            oof_m[va_i] = a_f * pm[va_i] + b_f
        cal_oof[:, m_idx] = oof_m
        r2_m = float(1.0 - np.mean((ys - oof_m) ** 2) / var_y)
        indiv_r2[nm] = round(r2_m, 4)

        # Fit full affine calibration strictly on stabilizing data (with non-negative slope requirement
        # so inverted/anti-correlated decoy models are rejected cleanly!)
        vx_full = float(np.var(pm))
        a_full = float(np.cov(pm, ys, ddof=0)[0, 1] / (vx_full + 1e-8)) if vx_full >= 1e-12 else 0.0
        b_full = float(np.mean(ys) - a_full * np.mean(pm))
        cal_params.append((a_full, b_full))

        # Scale-invariant positive correlation check (works regardless of unit ratio between p and y!)
        corr_full = float(np.cov(pm, ys, ddof=0)[0, 1] / (math.sqrt(max(vx_full, 1e-12) * var_y) + 1e-12)) if vx_full >= 1e-12 else 0.0
        if a_full > 0.0 and corr_full > 0.05 and pos_slope_folds >= max(1, len(folds) // 2) and r2_m > 0.02:
            accepted_m.append(m_idx)
        else:
            rejected_names.append(nm)

    if not accepted_m:
        y_mean = float(np.mean(ys))
        rep = ModelMergeReport(
            mode=mode, model_names=names, model_weights={nm: 0.0 for nm in names},
            rejected_models=list(names), oof_individual_r2=indiv_r2, oof_merged_r2=0.0,
            used_unlabeled_stabilizer=(Xu is not None), used_local_gating=False,
            used_neural_stabilizer=False, gigo_fallback_to_primary=True, stabilizer_disagreement_std=0.0,
        )
        return ReconciledModel(
            predict_fn=lambda X_in, ym=y_mean: np.full(len(np.atleast_2d(X_in)), ym),
            uncertainty_fn=lambda X_in, ys_sd=float(np.std(ys)): np.full(len(np.atleast_2d(X_in)), ys_sd),
            report=rep,
        )

    # Step 2: Scale-invariant Simplex Kantorovich + Gol'shtein-Tret'yakov unlabeled-consensus weights!
    K_acc = len(accepted_m)
    P_acc_oof = cal_oof[:, accepted_m]  # (n, K_acc)
    # Inverse-MSE Kantorovich prior weights (scale-invariant via var_y floor)
    mse_acc = np.maximum(np.mean((ys[:, None] - P_acc_oof) ** 2, axis=0), 1e-6 * var_y)
    w_prior = (1.0 / mse_acc) / np.sum(1.0 / mse_acc)

    # Unlabeled consensus stabilization matrix: penalizes deviating from consensus on Xu
    # (prevents overfitting weights to a tiny labeled stabilizing set!)
    C_unlab = np.zeros((K_acc, K_acc), dtype=np.float64)
    if raw_P_u is not None and K_acc >= 2:
        Pu_cal = np.column_stack([cal_params[m_i][0] * raw_P_u[:, m_i] + cal_params[m_i][1] for m_i in accepted_m])
        pu_cons = Pu_cal @ w_prior
        D_u = Pu_cal - pu_cons[:, None]
        C_unlab = (float(unlabeled_stab_weight) * (n / max(len(Pu_cal), 1))) * (D_u.T @ D_u)

    prox_lam = 0.02 * var_y

    def _fit_simplex_weights(P_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        # Scale-invariant projected gradient descent on simplex with proximal + unlabeled stabilizer
        w = w_prior.copy()
        H = (P_tr.T @ P_tr) / max(len(y_tr), 1) + C_unlab / max(len(y_tr), 1) + prox_lam * np.eye(K_acc)
        g0 = (P_tr.T @ y_tr) / max(len(y_tr), 1) + prox_lam * w_prior
        lr = 0.5 / max(float(np.linalg.norm(H, ord=2)), 1e-12)
        for _ in range(150):
            grad = H @ w - g0
            w = w - lr * grad
            # Exact Euclidean projection onto probability simplex
            u = np.sort(w)[::-1]
            cssv = np.cumsum(u) - 1.0
            ind = np.arange(1, K_acc + 1)
            cond = u - cssv / ind > 0
            rho = int(ind[cond][-1])
            theta = cssv[cond][-1] / float(rho)
            w = np.maximum(w - theta, 0.0)
        return w / max(float(np.sum(w)), 1e-12)

    # Evaluate global merge strictly OOF on groups_stab
    oof_global = np.zeros(n, dtype=np.float64)
    for tr_i, va_i in folds:
        wf = _fit_simplex_weights(P_acc_oof[tr_i], ys[tr_i])
        oof_global[va_i] = P_acc_oof[va_i] @ wf
    mse_global_oof = float(np.mean((ys - oof_global) ** 2))
    w_global = _fit_simplex_weights(P_acc_oof, ys)

    # Step 3: Optional Dudkin-Ershov context-gated local merge (adopted ONLY if strictly better OOF!)
    use_gate = False
    W_gate: Optional[np.ndarray] = None
    mu_x_g = Xs.mean(axis=0)
    sd_x_g = np.where(Xs.std(axis=0) > 1e-8, Xs.std(axis=0), 1.0)
    if enable_local_gating and K_acc >= 2 and n >= 24:
        Zx = (Xs - mu_x_g[None, :]) / sd_x_g[None, :]
        Zx_b = np.hstack([Zx, np.ones((n, 1), dtype=np.float64)])
        # Target soft responsibility per sample = inverse squared error of each accepted model!
        err2 = np.maximum((ys[:, None] - P_acc_oof) ** 2, 1e-4 * var_y)
        inv_e = 1.0 / err2
        R_soft = inv_e / np.sum(inv_e, axis=1, keepdims=True)
        # Centered & clipped log-responsibilities avoid -inf outliers while staying crisp at regime boundaries!
        log_R = np.log(np.clip(R_soft, 0.02, 0.98))
        log_R = np.clip(log_R - np.mean(log_R, axis=1, keepdims=True), -2.5, 2.5)
        I_g = np.eye(Zx_b.shape[1], dtype=np.float64) * 3.0
        I_g[-1, -1] = 1e-3

        oof_gated = np.zeros(n, dtype=np.float64)
        for tr_i, va_i in folds:
            Wg_f = np.linalg.solve(Zx_b[tr_i].T @ Zx_b[tr_i] + I_g, Zx_b[tr_i].T @ log_R[tr_i])
            logits_va = 2.0 * (Zx_b[va_i] @ Wg_f)
            logits_va -= np.max(logits_va, axis=1, keepdims=True)
            sw = np.exp(logits_va)
            sw /= np.sum(sw, axis=1, keepdims=True)
            w_loc = 0.85 * sw + 0.15 * w_global[None, :]
            oof_gated[va_i] = np.sum(w_loc * P_acc_oof[va_i], axis=1)
        mse_gated_oof = float(np.mean((ys - oof_gated) ** 2))
        if mse_gated_oof < mse_global_oof - 0.015 * var_y:
            use_gate = True
            W_gate = np.linalg.solve(Zx_b.T @ Zx_b + I_g, Zx_b.T @ log_R)
            final_oof_r2 = float(1.0 - mse_gated_oof / var_y)
        else:
            final_oof_r2 = float(1.0 - mse_global_oof / var_y)
    else:
        final_oof_r2 = float(1.0 - mse_global_oof / var_y)

    # Disagreement std across accepted models on stabilizing data
    P_acc_full = np.column_stack([cal_params[m_i][0] * raw_P_s[:, m_i] + cal_params[m_i][1] for m_i in accepted_m])
    dis_std = float(np.mean(np.std(P_acc_full, axis=1))) if K_acc >= 2 else 0.0
    base_err = math.sqrt(max(mse_global_oof, 1e-6))

    def _eval_calibrated(X_in: np.ndarray) -> np.ndarray:
        Xa = np.atleast_2d(np.asarray(X_in, dtype=np.float64))
        return np.column_stack([
            cal_params[m_i][0] * _call_model(models[names[m_i]], Xa).ravel() + cal_params[m_i][1]
            for m_i in accepted_m
        ])

    def _pred_same(X_in: np.ndarray) -> np.ndarray:
        Xa = np.atleast_2d(np.asarray(X_in, dtype=np.float64))
        P_cal = _eval_calibrated(Xa)
        if use_gate and W_gate is not None:
            Zx = (Xa - mu_x_g[None, :]) / sd_x_g[None, :]
            # Clamp standardized features when far OOD so local gate decays safely instead of exploding!
            Zx = np.clip(Zx, -4.0, 4.0)
            Zb = np.hstack([Zx, np.ones((len(Xa), 1), dtype=np.float64)])
            lg = 2.0 * (Zb @ W_gate)
            lg -= np.max(lg, axis=1, keepdims=True)
            sw = np.exp(lg)
            sw /= np.sum(sw, axis=1, keepdims=True)
            w_loc = 0.85 * sw + 0.15 * w_global[None, :]
            return np.sum(w_loc * P_cal, axis=1)
        return P_cal @ w_global

    def _unc_same(X_in: np.ndarray) -> np.ndarray:
        P_cal = _eval_calibrated(X_in)
        epistemic = np.std(P_cal, axis=1) if K_acc >= 2 else np.zeros(len(P_cal))
        return np.sqrt(base_err ** 2 + epistemic ** 2)

    w_dict = {nm: 0.0 for nm in names}
    for k_i, m_i in enumerate(accepted_m):
        w_dict[names[m_i]] = round(float(w_global[k_i]), 4)

    rep = ModelMergeReport(
        mode=mode,
        model_names=names,
        model_weights=w_dict,
        rejected_models=rejected_names,
        oof_individual_r2=indiv_r2,
        oof_merged_r2=round(final_oof_r2, 4),
        used_unlabeled_stabilizer=(Xu is not None),
        used_local_gating=use_gate,
        used_neural_stabilizer=False,
        gigo_fallback_to_primary=False,
        stabilizer_disagreement_std=round(dis_std, 4),
    )
    return ReconciledModel(predict_fn=_pred_same, uncertainty_fn=_unc_same, report=rep)


class CrossModalReconciliationWorker:
    """Tier 2E H-ASA Specialist: Automatic OOD audit + Full-Model Reconciliation & Merging.

    Dispatched automatically by `StrategicMetaAuditor` inside `HASAOrchestrator`:
      1. Automatically audits OOD shift (`detect_cross_modal_ood`) between `X_train` and `X_screen`
         (and against optional `X_unlab_stab`).
      2. Reconciles the supplied full models (`models`) with the current H-ASA champion using
         `merge_cross_modal_models(...)` strictly on `(X_screen, y_screen, groups_screen)` +
         optional unlabeled stabilizing manifold `X_unlab_stab` (NEVER touching `X_confirm`!).
      3. Emits a calibrated `PillarProposal` directly to `Tier0Gatekeeper` on untouched `val_confirm`.
    """

    role = "2E_cross_modal_reconcile"

    def __init__(
        self,
        models: Dict[str, Any],
        *,
        mode: str = "cross_modal_residual",
        X_unlab_stab: Optional[np.ndarray] = None,
        enable_local_gating: bool = True,
        enable_neural_stabilizer: bool = True,
        min_oof_gain_r2: float = 0.01,
        name: str = "CrossModal_Reconciled",
        seed: int = 42,
    ) -> None:
        self.models = dict(models)
        self.mode = str(mode)
        self.X_unlab_stab = X_unlab_stab
        self.enable_local_gating = bool(enable_local_gating)
        self.enable_neural_stabilizer = bool(enable_neural_stabilizer)
        self.min_oof_gain_r2 = float(min_oof_gain_r2)
        self.name = str(name)
        self.seed = int(seed)
        self.last_ood_report_: Optional[OODModalityReport] = None
        self.last_reconciled_model_: Optional[ReconciledModel] = None

    def run(
        self,
        X_train: np.ndarray,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
        anchor_proposal: Optional[PillarProposal] = None,
        groups_screen: Optional[np.ndarray] = None,
    ) -> Optional[PillarProposal]:
        self.last_ood_report_ = detect_cross_modal_ood(
            X_train,
            self.X_unlab_stab if self.X_unlab_stab is not None else X_screen,
            seed=self.seed,
        )
        merge_dict: Dict[str, Any] = {}
        primary_name: Optional[str] = None
        if anchor_proposal is not None and callable(anchor_proposal.predictor_fn):
            primary_name = f"anchor_{anchor_proposal.name}"
            merge_dict[primary_name] = anchor_proposal.predictor_fn
        merge_dict.update(self.models)

        if len(merge_dict) == 0:
            return None

        reconciled = merge_cross_modal_models(
            merge_dict,
            X_screen,
            y_screen,
            groups_stab=groups_screen,
            X_unlab_stab=self.X_unlab_stab,
            mode=self.mode,
            primary_model_name=primary_name,
            enable_local_gating=self.enable_local_gating,
            enable_neural_stabilizer=self.enable_neural_stabilizer,
            min_oof_gain_r2=self.min_oof_gain_r2,
            seed=self.seed,
        )
        self.last_reconciled_model_ = reconciled
        if reconciled.report_.gigo_fallback_to_primary:
            return None

        pred_sc, sig_sc = reconciled.predict_with_uncertainty(X_screen)
        pred_cf, sig_cf = reconciled.predict_with_uncertainty(X_confirm)
        return PillarProposal(
            name=f"{self.name}_c{cycle_idx}",
            role=self.role,
            pred_screen=pred_sc,
            pred_confirm=pred_cf,
            sigma_screen=sig_sc,
            sigma_confirm=sig_cf,
            n_params=max(2, len(merge_dict) * 2),
            struct_bits=float(6.0 * len(self.models) + (8.0 if reconciled.report_.used_neural_stabilizer else 0.0)),
            n_candidates_searched=max(1, len(self.models)),
            predictor_fn=reconciled.predict,
            sigma_fn=lambda X_in, rm=reconciled: rm.predict_with_uncertainty(X_in)[1],
            provenance={
                "source": "2E_cross_modal_reconcile",
                "ood_report": self.last_ood_report_.to_dict(),
                "merge_report": reconciled.report_.to_dict(),
            },
        )


__all__ = [
    "CrossModalBridgeReport",
    "CrossModalReconciler",
    "CrossModalReconciliationWorker",
    "ModalityChannel",
    "ModalityFeatureInjector",
    "ModelMergeReport",
    "MultiChannelCrossModalRouter",
    "OODModalityReport",
    "ReconciledModel",
    "build_cross_modal_pillar",
    "compute_modality_balanced_weights",
    "detect_cross_modal_ood",
    "detect_cross_modal_ood_files",
    "merge_cross_modal_models",
]
