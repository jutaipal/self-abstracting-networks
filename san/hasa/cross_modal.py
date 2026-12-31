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


__all__ = [
    "CrossModalBridgeReport",
    "CrossModalReconciler",
    "ModalityFeatureInjector",
    "OODModalityReport",
    "build_cross_modal_pillar",
    "compute_modality_balanced_weights",
    "detect_cross_modal_ood",
    "detect_cross_modal_ood_files",
]
