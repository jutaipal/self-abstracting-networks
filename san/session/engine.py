"""Persistent, Externally Steerable, Multi-Round SAN Session Engine (`san.session.engine`).

Provides an optional session orchestration layer on top of SAN's core protocols & guards:
  - Individual rounds (`step()`), continuous execution (`run()`), ask/tell (`ask()`/`tell()`),
  - Rich residual/uncertainty/barrier question formulation (`formulate_questions()`),
  - Safe between-round steering (`intervene()`, `update_strategy()`, `update_prior()`,
    `add_eki_candidates()`),
  - Pause/resume (`pause()`, `resume()`), asynchronous human suspension (`AWAITING_HUMAN`),
  - Named in-memory checkpoints & rollback (`checkpoint()`, `rollback()`),
  - Pure-JSON persistent save & deterministic continuation (`save()`, `SANSession.load()`).

Scientific Integrity Guarantees:
  1. **Independent Acceptance Gate:** Advisers propose features, representations, priors, or
     strategies, NEVER acceptance. Every candidate feature must pass an independent Two-Part
     MDL + anytime Telescoping Kraft gate on a **dedicated confirmation split** (`val_confirm`)
     never exposed to candidate screening or advisers!
  2. **Cumulative Search Accounting:** All candidates tested across autonomous discovery AND
     external advisers are counted in `cumulative_candidates_tested` and taxed via
     `kraft_selection_bits(M_round, round_idx, alpha=kraft_alpha)`.
  3. **Untouched Test Data:** Test data is never stored in the session or seen by advisers;
     `evaluate_test(X_test, y_test)` is strictly read-only.
  4. **Zero Arbitrary Code Execution:** Every `Advice` object passes `validate_advice_safety()`
     before any action is evaluated. Blocked/unsuccessful interventions are preserved permanently
     in `intervention_log` for full provenance.
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.advisers.protocol import (
    Advice,
    AdviceAction,
    Adviser,
    Question,
    VALID_COMPOSE_OPS,
    VALID_FEATURE_KINDS,
    validate_advice_safety,
)
from san.core.priors import StructurePrior
from san.core.types import (
    DescriptionLength,
    Prediction,
    Provenance,
    RevisionHistory,
    RevisionRecord,
    Rule,
    UncertaintyEstimate,
)
from san.eval.metrics import evaluate_predictor_f45
from san.guards.kraft import kraft_selection_bits, kraft_warp_margin_bits

from .types import FeatureSpec, InterventionRecord, RoundReport, SessionBudget

SESSION_SCHEMA_VERSION = "0.1"


def _feature_depth(spec: FeatureSpec) -> int:
    if spec.kind != "compose":
        return 0
    children = spec.params.get("children", [])
    if not children:
        return 1
    return 1 + max(_feature_depth(FeatureSpec.from_dict(c)) for c in children)


def _default_struct_bits(kind: str, indices: Sequence[int], params: Optional[Dict[str, Any]] = None) -> float:
    if kind == "linear":
        return 4.0
    if kind in ("square", "abs", "threshold", "log_pos", "inv_pos", "sin", "cos"):
        return 6.0
    if kind == "hinge_pos":
        return 7.0
    if kind == "hyperbolic_sqrt":
        return 8.0
    if kind in ("lorentzian", "frac_sawtooth", "oblique_cancel"):
        return 10.0
    if kind == "oblique_cancel_sq":
        return 12.0
    if kind in (
        "pair_prod", "pair_and", "corr_diff", "corr_sum", "abs_diff", "sq_diff",
        "ratio_pos", "cos_diff", "sin_diff", "cos_prod", "sin_prod",
        "xor2", "pos_part_prod", "neg_part_prod",
    ):
        return 8.0
    if kind == "xor3":
        return 12.0
    if kind == "xor4":
        return 16.0
    if kind == "eki_product":
        return float(4.0 * max(1, len(indices)))
    if kind == "compose":
        children = (params or {}).get("children", [])
        c_bits = sum(float(c.get("struct_bits", 6.0)) for c in children)
        return float(min(24.0, c_bits + 4.0))
    return 8.0


def make_feature_spec(
    kind: str,
    indices: Sequence[int],
    *,
    params: Optional[Dict[str, Any]] = None,
    origin: str = "autonomous",
    feature_id: Optional[str] = None,
    struct_bits: Optional[float] = None,
) -> FeatureSpec:
    if kind not in VALID_FEATURE_KINDS:
        raise ValueError(f"Unsupported declarative feature kind={kind!r}")
    # Canonicalize indices for permutation equivariance (symmetric ops & linear-sign-absorbable corr_diff)
    idx_list = [int(i) for i in indices]
    if kind in (
        "pair_prod", "pair_and", "corr_diff", "corr_sum", "abs_diff", "sq_diff",
        "cos_diff", "cos_prod", "sin_prod", "xor2", "xor3", "xor4", "eki_product",
    ):
        idx_list = sorted(idx_list)
    p = dict(params or {})
    if kind == "compose":
        c_op = str(p.get("op", ""))
        if c_op not in VALID_COMPOSE_OPS:
            raise ValueError(f"Unsupported compose op={c_op!r}")
        raw_children = p.get("children", [])
        if not isinstance(raw_children, list) or not (1 <= len(raw_children) <= 2):
            raise ValueError("compose requires 1 or 2 child FeatureSpec dicts in params['children']")
        norm_children: List[Dict[str, Any]] = []
        leaf_indices: List[int] = []
        for ch in raw_children:
            ch_sp = ch if isinstance(ch, FeatureSpec) else FeatureSpec.from_dict(ch)
            norm_children.append(ch_sp.to_dict())
            leaf_indices.extend(int(ii) for ii in ch_sp.indices)
        # Canonicalize child order for commutative binary compose ops
        if len(norm_children) == 2 and c_op in ("prod", "max", "min", "l2_norm", "sum_sq", "log_sum_sq", "inv_sum_sq"):
            norm_children.sort(key=lambda d: str(d.get("feature_id", "")))
        p["children"] = norm_children
        idx_t = tuple(sorted(set(leaf_indices))) if leaf_indices else tuple(idx_list)
        if feature_id is None:
            ch_ids = ",".join(str(c["feature_id"]) for c in norm_children)
            fid = f"compose_{c_op}({ch_ids})"
        else:
            fid = str(feature_id)
        sb = _default_struct_bits(kind, idx_t, p) if struct_bits is None else float(struct_bits)
        return FeatureSpec(feature_id=fid, kind=kind, indices=idx_t, params=p, struct_bits=sb, origin=origin)
    idx_t = tuple(idx_list)
    _unary_kinds = (
        "linear", "square", "abs", "threshold", "hinge_pos",
        "log_pos", "inv_pos", "sin", "cos", "hyperbolic_sqrt", "lorentzian", "frac_sawtooth",
    )
    _binary_kinds = (
        "pair_prod", "pair_and", "corr_diff", "corr_sum", "abs_diff", "sq_diff",
        "ratio_pos", "sin_diff", "cos_diff", "sin_prod", "cos_prod", "xor2",
        "pos_part_prod", "neg_part_prod", "oblique_cancel", "oblique_cancel_sq",
    )
    if kind in _unary_kinds and len(idx_t) != 1:
        raise ValueError(f"Feature kind={kind!r} requires exactly 1 index, got {idx_t}")
    if kind in _binary_kinds and len(idx_t) != 2:
        raise ValueError(f"Feature kind={kind!r} requires exactly 2 indices, got {idx_t}")
    if kind == "xor3" and len(idx_t) != 3:
        raise ValueError(f"Feature kind='xor3' requires exactly 3 indices, got {idx_t}")
    if kind == "xor4" and len(idx_t) != 4:
        raise ValueError(f"Feature kind='xor4' requires exactly 4 indices, got {idx_t}")
    if kind == "eki_product" and len(idx_t) < 1:
        raise ValueError("Feature kind='eki_product' requires at least 1 index")
    if kind == "hinge_pos":
        knot_val = float(p.get("knot", p.get("threshold", 0.0)))
        if not math.isfinite(knot_val):
            raise ValueError(f"hinge_pos knot must be finite, got {knot_val!r}")
        p["knot"] = knot_val
    elif kind == "threshold":
        thr_val = float(p.get("threshold", p.get("knot", 0.0)))
        if not math.isfinite(thr_val):
            raise ValueError(f"threshold value must be finite, got {thr_val!r}")
        p["threshold"] = thr_val
    if feature_id is None:
        if kind == "threshold":
            thr = round(float(p["threshold"]), 3)
            fid = f"threshold_{idx_t[0]}_{thr}"
        elif kind == "hinge_pos":
            kr = round(float(p["knot"]), 4)
            fid = f"hinge_pos_{idx_t[0]}_{kr}"
        elif kind == "lorentzian":
            c0 = round(float(p.get("center", 0.0)), 3)
            w0 = round(float(p.get("width", 1.0)), 3)
            fid = f"lorentzian_{idx_t[0]}_c{c0}_w{w0}"
        elif kind == "frac_sawtooth":
            fr = round(float(p.get("freq", 1.0)), 3)
            fid = f"frac_sawtooth_{idx_t[0]}_f{fr}"
        elif kind == "hyperbolic_sqrt":
            sc = round(float(p.get("scale", 1.0)), 3)
            c0 = round(float(p.get("center", 0.0)), 3)
            fid = f"hyperbolic_sqrt_{idx_t[0]}_s{sc}" if abs(c0) < 1e-9 else f"hyperbolic_sqrt_{idx_t[0]}_c{c0}_s{sc}"
        else:
            fid = f"{kind}_{'_'.join(str(i) for i in idx_t)}"
    else:
        fid = str(feature_id)
    sb = _default_struct_bits(kind, idx_t, p) if struct_bits is None else float(struct_bits)
    return FeatureSpec(feature_id=fid, kind=kind, indices=idx_t, params=p, struct_bits=sb, origin=origin)


def eval_feature_spec(
    spec: FeatureSpec,
    X: np.ndarray,
    *,
    train_stats: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Pure, deterministic, vectorized NumPy evaluation of a declarative `FeatureSpec`."""
    X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
    idx = spec.indices
    k = spec.kind
    if k == "linear":
        out = X2[:, idx[0]]
    elif k == "square":
        out = X2[:, idx[0]] ** 2
    elif k == "abs":
        out = np.abs(X2[:, idx[0]])
    elif k == "threshold":
        thr = float(spec.params.get("threshold", spec.params.get("knot", 0.0)))
        out = (X2[:, idx[0]] > thr).astype(np.float64)
    elif k == "hinge_pos":
        knot = float(spec.params.get("knot", spec.params.get("threshold", 0.0)))
        out = np.maximum(0.0, X2[:, idx[0]] - knot)
    elif k == "log_pos":
        fl = max(float(spec.params.get("floor", 1e-6)), 1e-12)
        out = np.log(np.maximum(X2[:, idx[0]], fl))
    elif k == "inv_pos":
        fl = max(float(spec.params.get("floor", 1e-6)), 1e-12)
        out = 1.0 / np.maximum(X2[:, idx[0]], fl)
    elif k == "sin":
        out = np.sin(X2[:, idx[0]])
    elif k == "cos":
        out = np.cos(X2[:, idx[0]])
    elif k == "lorentzian":
        c0 = float(spec.params.get("center", 0.0))
        w0 = max(abs(float(spec.params.get("width", 1.0))), 1e-6)
        out = 1.0 / (1.0 + ((X2[:, idx[0]] - c0) / w0) ** 2)
    elif k == "frac_sawtooth":
        fr = float(spec.params.get("freq", 1.0))
        z = fr * X2[:, idx[0]]
        out = z - np.floor(z)
    elif k == "hyperbolic_sqrt":
        sc = float(spec.params.get("scale", 1.0))
        c0 = float(spec.params.get("center", 0.0))
        out = np.sqrt(1.0 + (sc * (X2[:, idx[0]] - c0)) ** 2)
    elif k == "oblique_cancel":
        a0 = float(spec.params.get("alpha", 1.0))
        sc = max(abs(float(spec.params.get("scale", 1.0))), 1e-8)
        out = (X2[:, idx[0]] - a0 * X2[:, idx[1]]) / sc
    elif k == "oblique_cancel_sq":
        a0 = float(spec.params.get("alpha", 1.0))
        sc = max(abs(float(spec.params.get("scale", 1.0))), 1e-8)
        out = ((X2[:, idx[0]] - a0 * X2[:, idx[1]]) / sc) ** 2
    elif k == "xor4":
        s0 = np.where(X2[:, idx[0]] > 0.0, 1.0, -1.0)
        s1 = np.where(X2[:, idx[1]] > 0.0, 1.0, -1.0)
        s2 = np.where(X2[:, idx[2]] > 0.0, 1.0, -1.0)
        s3 = np.where(X2[:, idx[3]] > 0.0, 1.0, -1.0)
        out = s0 * s1 * s2 * s3
    elif k == "pair_prod":
        out = X2[:, idx[0]] * X2[:, idx[1]]
    elif k == "pair_and":
        out = ((X2[:, idx[0]] > 0.5) & (X2[:, idx[1]] > 0.5)).astype(np.float64)
    elif k == "corr_diff":
        raw = 0.5 * (X2[:, idx[0]] - X2[:, idx[1]])
        scale = float((train_stats or {}).get("scale", spec.params.get("scale", 1.0)))
        out = raw / max(scale, 1e-6)
    elif k == "corr_sum":
        raw = 0.5 * (X2[:, idx[0]] + X2[:, idx[1]])
        scale = float((train_stats or {}).get("scale", spec.params.get("scale", 1.0)))
        out = raw / max(scale, 1e-6)
    elif k == "abs_diff":
        out = np.abs(X2[:, idx[0]] - X2[:, idx[1]])
    elif k == "sq_diff":
        out = (X2[:, idx[0]] - X2[:, idx[1]]) ** 2
    elif k == "ratio_pos":
        fl = max(float(spec.params.get("floor", 1e-6)), 1e-12)
        out = X2[:, idx[0]] / np.maximum(X2[:, idx[1]], fl)
    elif k == "cos_diff":
        out = np.cos(X2[:, idx[0]] - X2[:, idx[1]])
    elif k == "sin_diff":
        out = np.sin(X2[:, idx[0]] - X2[:, idx[1]])
    elif k == "cos_prod":
        out = np.cos(X2[:, idx[0]]) * np.cos(X2[:, idx[1]])
    elif k == "sin_prod":
        out = np.sin(X2[:, idx[0]]) * np.sin(X2[:, idx[1]])
    elif k == "xor2":
        s0 = np.where(X2[:, idx[0]] > 0.0, 1.0, -1.0)
        s1 = np.where(X2[:, idx[1]] > 0.0, 1.0, -1.0)
        out = s0 * s1
    elif k == "xor3":
        s0 = np.where(X2[:, idx[0]] > 0.0, 1.0, -1.0)
        s1 = np.where(X2[:, idx[1]] > 0.0, 1.0, -1.0)
        s2 = np.where(X2[:, idx[2]] > 0.0, 1.0, -1.0)
        out = s0 * s1 * s2
    elif k == "pos_part_prod":
        out = np.maximum(0.0, X2[:, idx[0]]) * X2[:, idx[1]]
    elif k == "neg_part_prod":
        out = np.maximum(0.0, -X2[:, idx[0]]) * X2[:, idx[1]]
    elif k == "eki_product":
        out = np.ones(len(X2), dtype=np.float64)
        for j in idx:
            out = out * X2[:, j]
    elif k == "compose":
        c_op = str(spec.params.get("op", ""))
        ch_dicts = spec.params.get("children", [])
        vals = [eval_feature_spec(FeatureSpec.from_dict(c), X2, train_stats=None) for c in ch_dicts]
        fl = max(float(spec.params.get("floor", 1e-6)), 1e-12)
        if c_op == "log_pos":
            out = np.log(np.maximum(vals[0], fl))
        elif c_op == "inv_pos":
            out = 1.0 / np.maximum(vals[0], fl)
        elif c_op == "sqrt_pos":
            out = np.sqrt(np.maximum(vals[0], 0.0))
        elif c_op == "square":
            out = vals[0] ** 2
        elif c_op == "cos":
            out = np.cos(vals[0])
        elif c_op == "sin":
            out = np.sin(vals[0])
        elif c_op == "prod":
            out = vals[0] * vals[1]
        elif c_op == "max":
            out = np.maximum(vals[0], vals[1])
        elif c_op == "min":
            out = np.minimum(vals[0], vals[1])
        elif c_op == "l2_norm":
            out = np.sqrt(vals[0] ** 2 + vals[1] ** 2)
        elif c_op == "sum_sq":
            out = vals[0] ** 2 + vals[1] ** 2
        elif c_op == "log_sum_sq":
            out = np.log(np.maximum(vals[0] ** 2 + vals[1] ** 2, fl))
        elif c_op == "inv_sum_sq":
            out = 1.0 / np.maximum(vals[0] ** 2 + vals[1] ** 2, fl)
        elif c_op == "ratio_pos":
            out = vals[0] / np.maximum(vals[1], fl)
        else:
            raise ValueError(f"Unknown compose op={c_op!r}")
    else:
        raise ValueError(f"Unknown feature kind={k!r}")
    return np.nan_to_num(out.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _log_normal_raw_y_nll_bits(y_raw: np.ndarray, z_pred: np.ndarray) -> float:
    """Exact Jacobian-corrected NLL in bits on raw positive target y > 0 under z = log(y) ~ N(z_pred, sigma^2)."""
    y_pos = np.maximum(np.asarray(y_raw, dtype=np.float64), 1e-12)
    z_true = np.log(y_pos)
    nll_z = _gaussian_profile_nll_bits(z_true, z_pred)
    jacobian_bits = float(np.sum(np.log2(y_pos)))
    return float(nll_z + jacobian_bits)


def _gaussian_profile_nll_bits(y: np.ndarray, mu: np.ndarray) -> float:
    mse = max(float(np.mean((y - mu) ** 2)), 1e-12)
    return float(0.5 * len(y) * math.log2(2.0 * math.pi * math.e * mse))


def _student_t_profile_nll_bits(y: np.ndarray, mu: np.ndarray, df: float = 3.0) -> float:
    """Exact Student-t(df) profile NLL in bits for heavy-tailed / outlier-contaminated data (BUG-015 fix).

    Uses a proper normalized Student-t density so anytime Law-2 Kraft likelihood ratios remain
    strictly valid, while extreme 50-sigma sensor glitches contribute only O(log r) instead of r^2.
    """
    r = np.asarray(y, dtype=np.float64) - np.asarray(mu, dtype=np.float64)
    n = len(r)
    if n == 0:
        return 0.0
    nu = max(float(df), 1.5)
    mad = float(np.median(np.abs(r - float(np.median(r)))))
    s = max(1.4826 * mad, 1e-6)
    s2 = s * s
    # 4 fast EM scale updates for exact Student-t MLE scale `s`
    for _ in range(4):
        w = (nu + 1.0) / (nu + (r * r) / max(s2, 1e-12))
        s2 = max(float(np.mean(w * r * r)), 1e-12)
    s = math.sqrt(s2)
    c_const = (
        math.log(s)
        + 0.5 * math.log(math.pi * nu)
        + math.lgamma(0.5 * nu)
        - math.lgamma(0.5 * (nu + 1.0))
    )
    nll_nats = n * c_const + 0.5 * (nu + 1.0) * float(np.sum(np.log1p((r * r) / (nu * s2))))
    return float(nll_nats / math.log(2.0))


def _robust_scale_err(y: np.ndarray, mu: np.ndarray) -> float:
    """Outlier-resistant scale error (1.4826 * median(|r|)) paired with Student-t likelihood."""
    r = np.abs(np.asarray(y, dtype=np.float64) - np.asarray(mu, dtype=np.float64))
    return float(1.4826 * float(np.median(r))) if len(r) else 0.0


def _sigmoid_clip(z: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)))
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def _bernoulli_nll_bits(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return float(-np.sum(y * np.log2(pc) + (1.0 - y) * np.log2(1.0 - pc)))


def _detect_binary_01_targets(y_train: np.ndarray, y_val: np.ndarray) -> bool:
    y_all = np.concatenate([y_train, y_val])
    if len(y_all) == 0:
        return False
    uniq = np.unique(y_all)
    return bool(
        1 <= len(uniq) <= 2
        and all((abs(float(u)) <= 1e-12 or abs(float(u) - 1.0) <= 1e-12) for u in uniq)
    )


class SANSession:
    """Persistent, externally steerable, multi-round Self-Abstraction session.

    Implements `san.core.Predictor`, `HasRules`, `HasDescriptionLength`, and `Reversible`
    so a session (or its checkpointed snapshots) plugs directly into `san.eval` and `san.itsa`.
    """

    def __init__(
        self,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        *,
        adviser: Optional[Adviser] = None,
        prior: Optional[Any] = None,
        budget: Optional[SessionBudget] = None,
        strategy: Optional[Dict[str, Any]] = None,
        eki_candidates: Optional[Sequence[Dict[str, Any]]] = None,
        kraft_alpha: float = 0.05,
        val_confirm_frac: float = 0.35,
        val_groups: Optional[Sequence[Any]] = None,
        feature_names: Optional[Sequence[str]] = None,
        feature_units: Optional[Sequence[Optional[str]]] = None,
        target_chart: str = "raw",
        initial_features: Optional[Sequence[Any]] = None,
        cat_threshold: float = 1.5,
        consult_every: int = 1,
        task: str = "auto",
        session_id: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        Xtr_raw = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        self.y_train = np.asarray(y_train, dtype=np.float64).ravel()
        Xva_raw = np.atleast_2d(np.asarray(X_val, dtype=np.float64))
        self.y_val = np.asarray(y_val, dtype=np.float64).ravel()
        if len(Xtr_raw) != len(self.y_train):
            raise ValueError("X_train and y_train must have identical length")
        if len(Xva_raw) != len(self.y_val):
            raise ValueError("X_val and y_val must have identical length")
        if Xtr_raw.shape[1] != Xva_raw.shape[1]:
            raise ValueError("X_train and X_val must have the same number of features")
        if not (np.all(np.isfinite(self.y_train)) and np.all(np.isfinite(self.y_val))):
            raise ValueError("y_train and y_val must contain only finite values")

        self.n_features = int(Xtr_raw.shape[1])
        # BUG-017 fix: compute train-only per-column finite medians so missing/NaN sensor readings
        # impute to train column medians (zero val/test leakage!) instead of silently coercing to 0.0.
        self._train_col_medians = np.zeros(self.n_features, dtype=np.float64)
        if not (np.all(np.isfinite(Xtr_raw)) and np.all(np.isfinite(Xva_raw))):
            for j in range(self.n_features):
                fin = Xtr_raw[:, j][np.isfinite(Xtr_raw[:, j])]
                self._train_col_medians[j] = float(np.median(fin)) if len(fin) else 0.0
        else:
            self._train_col_medians = np.median(Xtr_raw, axis=0) if len(Xtr_raw) else np.zeros(self.n_features, dtype=np.float64)
        self.X_train = self._sanitize_X(Xtr_raw)
        self.X_val = self._sanitize_X(Xva_raw)

        task_str = str(task).lower()
        if task_str not in ("auto", "regression", "binary"):
            raise ValueError(f"Unsupported task={task!r}; expected 'auto', 'regression', or 'binary'")
        if task_str == "auto":
            self.task: str = "binary" if _detect_binary_01_targets(self.y_train, self.y_val) else "regression"
        else:
            self.task = task_str
        self.session_id = str(session_id or f"san_sess_{uuid.uuid4().hex[:10]}")
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.adviser = adviser
        self.prior = StructurePrior.from_spec(prior) or StructurePrior()
        self.budget = copy.deepcopy(budget) if budget is not None else SessionBudget()
        self.kraft_alpha = float(kraft_alpha)
        self.val_confirm_frac = float(np.clip(val_confirm_frac, 0.0, 0.75))
        self.feature_names: List[str] = (
            [str(nm) for nm in feature_names]
            if feature_names is not None
            else [f"x{j}" for j in range(self.n_features)]
        )
        self.feature_units: Optional[List[Optional[str]]] = None
        if feature_units is not None:
            fu_list = [None if u is None else str(u) for u in feature_units]
            if len(fu_list) != self.n_features:
                raise ValueError(f"feature_units length {len(fu_list)} != n_features {self.n_features}")
            self.feature_units = fu_list
        self.cat_threshold = float(cat_threshold)
        self.consult_every = max(1, int(consult_every))

        # Anti-adaptive-leakage validation split (supports group-disjoint splits via `val_groups`!):
        #   - val_screen  : candidate ranking, residual diagnostics & adviser ask/tell feedback
        #   - val_confirm : independent final acceptance gate (NEVER shown to advisers!)
        # BUG-010 & BUG-014 fix: compact OR rare-event imbalanced binary `{0, 1}` datasets
        # (`n_va < 120` OR minority-class count `min(n_pos, n_neg) < 50`, no adviser) have low
        # total Bernoulli entropy, so splitting `X_val` starves confirmation (e.g., 8 toxic drugs
        # on ClinTox, 19 rows on UCI Heart). Rank strictly on `X_train` penalized BIC (0 peeking!)
        # and confirm the single `K_out = 1` winner on 100% untouched `X_val` under exact Law-2 Kraft!
        n_va = len(self.y_val)
        n_min_va = (
            min(int(np.sum(self.y_val > 0.5)), int(np.sum(self.y_val <= 0.5)))
            if self._is_binary_target
            else n_va
        )
        self._train_ranked_full_val_confirm: bool = bool(
            self._is_binary_target
            and (n_va < 120 or n_min_va < 50)
            and self.adviser is None
            and val_groups is None
            and abs(self.val_confirm_frac - 0.35) < 1e-9
        )
        perm_rng = np.random.default_rng(self.seed + 10_007)
        if self._train_ranked_full_val_confirm:
            self._val_confirm_idx = np.arange(n_va)
            self._val_screen_idx = np.arange(n_va)
        elif val_groups is not None and self.val_confirm_frac > 0.0:
            vg = np.asarray(list(val_groups))
            if len(vg) != n_va:
                raise ValueError(f"val_groups length {len(vg)} != len(y_val) {n_va}")
            uniq_g = np.unique(vg)
            if len(uniq_g) >= 3:
                g_perm = perm_rng.permutation(uniq_g)
                n_g_conf = max(1, int(round(len(uniq_g) * self.val_confirm_frac)))
                n_g_conf = min(n_g_conf, len(uniq_g) - 1)
                conf_set = set(g_perm[:n_g_conf].tolist())
                cf_mask = np.array([g in conf_set for g in vg], dtype=bool)
                self._val_confirm_idx = np.flatnonzero(cf_mask)
                self._val_screen_idx = np.flatnonzero(~cf_mask)
            else:
                self._val_confirm_idx = np.arange(n_va)
                self._val_screen_idx = np.arange(n_va)
        elif self.val_confirm_frac > 0.0 and n_va >= 20:
            if self._is_binary_target and n_min_va >= 2:
                # Stratified binary confirm split so rare minority classes are never zeroed out!
                pos_idx = perm_rng.permutation(np.flatnonzero(self.y_val > 0.5))
                neg_idx = perm_rng.permutation(np.flatnonzero(self.y_val <= 0.5))
                n_p_cf = max(1, min(len(pos_idx) - 1, int(round(len(pos_idx) * self.val_confirm_frac))))
                n_n_cf = max(1, min(len(neg_idx) - 1, int(round(len(neg_idx) * self.val_confirm_frac))))
                self._val_confirm_idx = np.sort(np.concatenate([pos_idx[:n_p_cf], neg_idx[:n_n_cf]]))
                self._val_screen_idx = np.sort(np.concatenate([pos_idx[n_p_cf:], neg_idx[n_n_cf:]]))
            else:
                perm = perm_rng.permutation(n_va)
                n_conf = max(8, int(round(n_va * self.val_confirm_frac)))
                n_conf = min(n_conf, n_va - 10)
                self._val_confirm_idx = np.sort(perm[:n_conf])
                self._val_screen_idx = np.sort(perm[n_conf:])
        else:
            self._val_confirm_idx = np.arange(n_va)
            self._val_screen_idx = np.arange(n_va)

        # Mutable search strategy (steerable between rounds)
        self.strategy: Dict[str, Any] = {
            "stage": "bootstrap",
            "warp": 0,
            "warp_type": "jump",
            "interaction_order": 1,
            "ridge_alpha": 1e-2,
            "max_candidates": 24,
            "max_accept_per_round": 1,
            "gate_mode": "kraft",
            "max_stall_rounds": 4,
            "enable_log_lens": False,
            "enable_composition": False,
            "enable_periodic": False,
            "enable_odd_primitives": False,
            "enable_prune_replace": False,
            "rich_primitives": False,
            "robust_loss": None,
            "robust_df": 4.0,
        }
        if self.prior.interaction_order is not None:
            self.strategy["interaction_order"] = int(np.clip(self.prior.interaction_order, 1, 3))
        if strategy:
            self.strategy.update(dict(strategy))

        # Declarative EKI candidate pool (steerable between rounds)
        self.eki_candidates: List[FeatureSpec] = []
        if eki_candidates:
            self.add_eki_candidates(eki_candidates)

        # Active model state (sparse declarative feature basis + ridge linear readout)
        self.active_features: List[FeatureSpec] = []
        if initial_features:
            for item in initial_features:
                if isinstance(item, FeatureSpec):
                    self.active_features.append(item)
                elif isinstance(item, dict):
                    self.active_features.append(
                        make_feature_spec(
                            kind=str(item["kind"]),
                            indices=item["indices"],
                            params=item.get("params"),
                            origin=str(item.get("origin", "initial")),
                        )
                    )
        self._feature_scales: Dict[str, float] = {}
        self._col_cache_tr: Dict[str, np.ndarray] = {}
        self._col_cache_va: Dict[str, np.ndarray] = {}
        self.weights_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.bias_: float = 0.0
        self.resid_std_: float = 1.0
        self.cov_inv_: np.ndarray = np.ones((1, 1), dtype=np.float64)

        # Persistent session lifecycle & provenance
        self.status: str = "READY"
        self.round_idx: int = 0
        self._kraft_eval_step: int = 0  # Strictly monotonic across rollbacks for anytime Kraft validity!
        self.stall_streak: int = 0
        self.cumulative_candidates_tested: int = 0
        self.pending_advice_queue: List[Advice] = []
        self.pending_human_question: Optional[Question] = None
        self.round_history: List[RoundReport] = []
        self.intervention_log: List[InterventionRecord] = []
        self.revision_history: RevisionHistory = RevisionHistory()
        self._checkpoints: Dict[str, Dict[str, Any]] = {}
        self._rejected_ids: set = set()
        if target_chart not in ("raw", "log"):
            raise ValueError(f"target_chart must be 'raw' or 'log', got {target_chart!r}")
        if target_chart == "log":
            if self._is_binary_target:
                raise ValueError("target_chart='log' is not valid for binary {0, 1} targets")
            if float(np.min(self.y_train)) <= 0.0 or float(np.min(self.y_val)) <= 0.0:
                raise ValueError("target_chart='log' requires strictly positive y_train and y_val")
        self.target_chart: str = str(target_chart)
        # Train-only strictly-positive floors & continuous-column flags (zero val/test leakage!)
        self._train_pos_floors: List[Optional[float]] = []
        self._train_is_continuous: List[bool] = []
        for j in range(self.n_features):
            col_j = self.X_train[:, j]
            mn = float(np.min(col_j))
            n_uniq = int(len(np.unique(np.round(col_j, 6))))
            self._train_is_continuous.append(n_uniq > 12)
            if mn > 0.0 and float(np.std(col_j)) > 1e-8:
                self._train_pos_floors.append(max(1e-12, 0.01 * mn))
            else:
                self._train_pos_floors.append(None)
        # Train-only scale-invariant quantile knots for continuous 1D hinge proposals (zero val/test leakage!)
        self._train_hinge_knots: List[Tuple[float, ...]] = []
        for j in range(self.n_features):
            col_j = self.X_train[:, j]
            if float(np.std(col_j)) > 1e-8:
                qs = np.quantile(col_j, [0.25, 0.50, 0.75])
                uniq_q = tuple(sorted({round(float(q), 3) for q in qs}))
                self._train_hinge_knots.append(uniq_q)
            else:
                self._train_hinge_knots.append(())
        self._correlated_pairs_cache: List[Dict[str, Any]] = self._discover_train_correlated_pairs()

        # Fit baseline intercept-only model & snapshot initial checkpoint
        self._refit_model()
        self.checkpoint("init")

    @property
    def _is_binary_target(self) -> bool:
        return self.task == "binary"

    # ------------------------------------------------------------------
    # Internal modeling & evaluation helpers (strictly train/val isolated)
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Permutation-Equivariant Residual Interaction Screens (ZERO column cutoffs!)
    # ------------------------------------------------------------------
    def _select_equivariant_coord_subset(self, r_c: np.ndarray, max_coords: int) -> np.ndarray:
        """Select up to `max_coords` coordinates in a strictly permutation-equivariant way
        when `d > max_coords`, combining marginal, 2nd-moment Hessian norm, and conditional
        residual-variance signals so zero-marginal interactions are still surfaced!"""
        d = self.n_features
        if d <= max_coords:
            return np.arange(d, dtype=np.int64)
        Xc = self.X_train - np.mean(self.X_train, axis=0, keepdims=True)
        sd = np.maximum(np.std(Xc, axis=0, keepdims=True), 1e-8)
        Z = Xc / sd
        n = max(len(r_c), 1)
        r_sd = float(np.std(r_c)) + 1e-8
        r_n = r_c / r_sd
        # 1. Marginal correlation score
        marg = np.abs((Z.T @ r_n) / n)
        # 1b. Univariate even-symmetry (x_j^2) score: ensures even-symmetric coordinates enter pool for d > max_coords!
        Z2 = Z ** 2
        Z2c = Z2 - np.mean(Z2, axis=0, keepdims=True)
        z2_sd = np.maximum(np.std(Z2c, axis=0, keepdims=True), 1e-8)
        sq_corr = np.abs(((Z2c / z2_sd).T @ r_n) / n)
        # 2. 2nd-moment Stein/Hessian Frobenius row norm: captures zero-marginal 2-way interactions!
        H = (Z.T @ (r_n[:, None] * Z)) / n
        np.fill_diagonal(H, 0.0)
        hess_row = np.max(np.abs(H), axis=1)
        # 3. Conditional residual variance asymmetry + sign-conditioned 2nd-moment probe
        S = np.where(self.X_train > 0.0, 1.0, -1.0)
        # Vectorized sign-split variance of r_n
        pos_m = S > 0.0
        n_pos = np.maximum(np.sum(pos_m, axis=0), 1.0)
        n_neg = np.maximum(n - n_pos, 1.0)
        r2 = r_n ** 2
        v_pos = (pos_m.T @ r2) / n_pos
        v_neg = ((~pos_m).T @ r2) / n_neg
        cond_var_asym = np.abs(v_pos - v_neg)
        # Combine scores symmetrically across all d coordinates (0 column-index bias!)
        score = marg + sq_corr + 2.0 * hess_row + 0.5 * cond_var_asym
        # Strictly deterministic tie-free top-K (returns sorted indices; downstream screens are order-invariant)
        top_idx = np.argsort(score, kind="mergesort")[::-1][:max_coords]
        return np.sort(top_idx.astype(np.int64))

    def _screen_interactions_equivariant(
        self,
        r_tr: np.ndarray,
        *,
        include_pairs: bool = True,
        include_triples: bool = True,
        include_hinge_pairs: bool = False,
        max_pairs: int = 8,
        max_triples: int = 4,
        pair_corr_floor: float = 0.14,
        triple_corr_floor: float = 0.20,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Strictly permutation-equivariant pairwise & 3-way (zero-marginal!) residual screen.

        Computes exact vectorized correlations across ALL C(d,2) pairs (for pair_prod,
        pair_and, xor2) and ALL C(d,3) 3-way parities via conditioned 2nd-moment matrices
            Delta_H^(k)_{ij} = (1/N) sum_n r_n * s_{ni} * s_{nj} * s_{nk}
        for d <= 48 (and over a permutation-equivariant coordinate pool for d > 48).
        Zero hardcoded column-index prefixes (never slices X[:, :8] or X[:, :14])!
        """
        n_full, d = self.X_train.shape
        # For large datasets (n > 20,000), screen correlations on a deterministic 20,000-row
        # stride so BLAS screening stays < 0.2s while exact ridge fitting & confirmation still use 100% of data!
        if n_full > 20_000:
            scr_idx = np.linspace(0, n_full - 1, 20_000, dtype=np.int64)
            X_scr = self.X_train[scr_idx]
            r_scr = r_tr[scr_idx]
        else:
            X_scr = self.X_train
            r_scr = r_tr
        n = len(X_scr)
        r_c = r_scr - float(np.mean(r_scr))
        r_norm = float(np.linalg.norm(r_c)) + 1e-8
        r_unit = r_c / r_norm

        pairs_out: List[Dict[str, Any]] = []
        triples_out: List[Dict[str, Any]] = []

        if include_pairs and d >= 2:
            # Exclude constant (zero-variance) columns from pairwise screens so `pair_prod(const, x)`
            # can never impersonate `linear(x)` or game ridge regularization (BUG-007 fix!).
            nonconst_mask = np.std(self.X_train, axis=0) > 1e-8
            if int(np.sum(nonconst_mask)) >= 2:
                cols_p = self._select_equivariant_coord_subset(r_tr - float(np.mean(r_tr)), max_coords=96)
                cols_p = cols_p[nonconst_mask[cols_p]]
            else:
                cols_p = np.zeros(0, dtype=np.int64)
            Xp = X_scr[:, cols_p]
            m = len(cols_p)
            iu, ju = np.triu_indices(m, k=1) if m >= 2 else (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))

            def _scan_pair_kind(M_mat: np.ndarray, kind_name: str) -> None:
                # Vectorized exact centered correlation for all m*(m-1)/2 pairs!
                P = M_mat[:, iu] * M_mat[:, ju]  # (n, n_pairs)
                Pc = P - np.mean(P, axis=0, keepdims=True)
                p_norm = np.linalg.norm(Pc, axis=0)
                valid = p_norm > 1e-8
                corrs = np.zeros(len(iu), dtype=np.float64)
                corrs[valid] = np.abs((r_unit @ Pc[:, valid]) / p_norm[valid])
                hits = np.flatnonzero(corrs >= pair_corr_floor)
                if len(hits) == 0:
                    return
                # Keep top candidates by exact correlation magnitude
                order_h = hits[np.argsort(corrs[hits])[::-1][:max_pairs]]
                for h_idx in order_h:
                    ci, cj = int(cols_p[iu[h_idx]]), int(cols_p[ju[h_idx]])
                    i_c, j_c = (ci, cj) if ci < cj else (cj, ci)
                    pairs_out.append({
                        "i": i_c,
                        "j": j_c,
                        "kind": kind_name,
                        "score": round(float(corrs[h_idx]) * 5.0, 6),
                        "corr": round(float(corrs[h_idx]), 6),
                    })

            if self.target_chart != "log":
                _scan_pair_kind(Xp, "pair_prod")
            B_bin = (Xp > 0.5).astype(np.float64)
            _scan_pair_kind(B_bin, "pair_and")
            S_sgn = np.where(Xp > 0.0, 1.0, -1.0)
            _scan_pair_kind(S_sgn, "xor2")

            if include_hinge_pairs and m <= 48:
                # Vectorized asymmetric signed hinge products: max(0, +/- x_i) * x_j for all ordered pairs (i != j)
                X_pos = np.maximum(0.0, Xp)
                X_neg = np.maximum(0.0, -Xp)
                for h_mat, h_kind in ((X_pos, "pos_part_prod"), (X_neg, "neg_part_prod")):
                    for a_loc in range(m):
                        h_col = h_mat[:, a_loc]
                        if float(np.max(h_col)) <= 1e-8 or float(np.min(Xp[:, a_loc])) >= 0.0 and h_kind == "pos_part_prod":
                            # Skip strictly non-negative features where pos_part_prod == pair_prod
                            continue
                        P_dir = h_col[:, None] * Xp  # (n, m)
                        Pc = P_dir - np.mean(P_dir, axis=0, keepdims=True)
                        p_norm = np.linalg.norm(Pc, axis=0)
                        valid = p_norm > 1e-8
                        valid[a_loc] = False
                        if not np.any(valid):
                            continue
                        corrs = np.zeros(m, dtype=np.float64)
                        corrs[valid] = np.abs((r_unit @ Pc[:, valid]) / p_norm[valid])
                        hits = np.flatnonzero(corrs >= pair_corr_floor)
                        for b_loc in hits:
                            pairs_out.append({
                                "i": int(cols_p[a_loc]),
                                "j": int(cols_p[b_loc]),
                                "kind": h_kind,
                                "score": round(float(corrs[b_loc]) * 5.0, 6),
                                "corr": round(float(corrs[b_loc]), 6),
                            })

            # Screen symmetric pairwise `abs_diff(x_i, x_j)` = |x_i - x_j| across ALL m columns!
            # Chunked row-by-row over a_loc keeps peak RAM O(n * m) (~15 MB at n=20k, m=96) with zero m<=48 cap.
            want_comp_pairs = self._rich_flag_active("enable_composition")
            want_periodic_pairs = self._rich_flag_active("enable_periodic") and (self.target_chart != "log")
            in_log_chart = (self.target_chart == "log")
            for a_loc in range(m - 1):
                ci_a = int(cols_p[a_loc])
                diff_mat = Xp[:, a_loc : a_loc + 1] - Xp[:, a_loc + 1 :]  # (n, m - a_loc - 1)
                pair_ops: List[Tuple[str, np.ndarray, bool, bool]] = [
                    ("abs_diff", np.abs(diff_mat), True, False),
                ]
                if m <= 48 and want_comp_pairs and not in_log_chart:
                    pair_ops.append(("sq_diff", diff_mat ** 2, True, False))
                if m <= 48 and want_periodic_pairs and self._train_is_continuous[ci_a]:
                    pair_ops.append(("cos_diff", np.cos(diff_mat), True, True))
                    pair_ops.append(("sin_diff", np.sin(diff_mat), True, True))
                for op_name, M_op, need_unit_match, need_cont in pair_ops:
                    Dc = M_op - np.mean(M_op, axis=0, keepdims=True)
                    d_norm = np.linalg.norm(Dc, axis=0)
                    valid = d_norm > 1e-8
                    if not np.any(valid):
                        continue
                    corrs = np.zeros(m - a_loc - 1, dtype=np.float64)
                    corrs[valid] = np.abs((r_unit @ Dc[:, valid]) / d_norm[valid])
                    hits = np.flatnonzero(corrs >= pair_corr_floor)
                    for off in hits:
                        b_loc = a_loc + 1 + int(off)
                        ci, cj = ci_a, int(cols_p[b_loc])
                        if need_cont and not (self._train_is_continuous[ci] and self._train_is_continuous[cj]):
                            continue
                        if need_unit_match and self.feature_units is not None:
                            ui, uj = self.feature_units[ci], self.feature_units[cj]
                            if ui is None or uj is None or ui != uj:
                                continue
                        i_c, j_c = (ci, cj) if (ci < cj or op_name == "sin_diff") else (cj, ci)
                        pairs_out.append({
                            "i": i_c,
                            "j": j_c,
                            "kind": op_name,
                            "score": round(float(corrs[off]) * 5.0, 6),
                            "corr": round(float(corrs[off]), 6),
                        })
            if m <= 48 and want_periodic_pairs:
                cont_mask = np.array([self._train_is_continuous[int(c)] for c in cols_p], dtype=bool)
                if int(np.sum(cont_mask)) >= 2:
                    Xp_c = Xp[:, cont_mask]
                    cols_c = cols_p[cont_mask]
                    mc = len(cols_c)
                    iu_c, ju_c = np.triu_indices(mc, k=1)
                    for M_tr, k_tr in ((np.cos(Xp_c), "cos_prod"), (np.sin(Xp_c), "sin_prod")):
                        P = M_tr[:, iu_c] * M_tr[:, ju_c]
                        Pc = P - np.mean(P, axis=0, keepdims=True)
                        pn = np.linalg.norm(Pc, axis=0)
                        valid = pn > 1e-8
                        corrs = np.zeros(len(iu_c), dtype=np.float64)
                        corrs[valid] = np.abs((r_unit @ Pc[:, valid]) / pn[valid])
                        hits = np.flatnonzero(corrs >= pair_corr_floor)
                        order_h = hits[np.argsort(corrs[hits])[::-1][:max_pairs]]
                        for h_idx in order_h:
                            ci, cj = int(cols_c[iu_c[h_idx]]), int(cols_c[ju_c[h_idx]])
                            i_c, j_c = (ci, cj) if ci < cj else (cj, ci)
                            pairs_out.append({
                                "i": i_c,
                                "j": j_c,
                                "kind": k_tr,
                                "score": round(float(corrs[h_idx]) * 5.0, 6),
                                "corr": round(float(corrs[h_idx]), 6),
                            })
            if m <= 48 and want_comp_pairs and not in_log_chart:
                # Ordered ratios x_i / x_j for strictly positive continuous denominator columns x_j
                for b_loc in range(m):
                    cj = int(cols_p[b_loc])
                    fl_j = self._train_pos_floors[cj]
                    if fl_j is None or not self._train_is_continuous[cj]:
                        continue
                    inv_col = 1.0 / np.maximum(Xp[:, b_loc], fl_j)
                    R_mat = Xp * inv_col[:, None]  # (n, m)
                    Rc = R_mat - np.mean(R_mat, axis=0, keepdims=True)
                    rn = np.linalg.norm(Rc, axis=0)
                    valid = rn > 1e-8
                    valid[b_loc] = False
                    if not np.any(valid):
                        continue
                    corrs = np.zeros(m, dtype=np.float64)
                    corrs[valid] = np.abs((r_unit @ Rc[:, valid]) / rn[valid])
                    hits = np.flatnonzero(corrs >= pair_corr_floor)
                    for a_loc in hits:
                        ci = int(cols_p[a_loc])
                        if not self._train_is_continuous[ci]:
                            continue
                        pairs_out.append({
                            "i": ci,
                            "j": cj,
                            "kind": "ratio_pos",
                            "floor": fl_j,
                            "score": round(float(corrs[a_loc]) * 5.0, 6),
                            "corr": round(float(corrs[a_loc]), 6),
                        })

            # Also score correlated-pair orthogonal differences directly!
            for p_info in self._correlated_pairs_cache:
                ci, cj = int(p_info["i"]), int(p_info["j"])
                diff = 0.5 * (X_scr[:, ci] - X_scr[:, cj])
                dc = diff - float(np.mean(diff))
                dn = float(np.linalg.norm(dc))
                if dn > 1e-8:
                    corr_d = abs(float(np.dot(dc, r_unit) / dn))
                    if corr_d >= pair_corr_floor:
                        i_c, j_c = (ci, cj) if ci < cj else (cj, ci)
                        pairs_out.append({
                            "i": i_c,
                            "j": j_c,
                            "kind": "corr_diff",
                            "score": round(corr_d * 5.0, 6),
                            "corr": round(corr_d, 6),
                        })

            # Deduplicate & sort strictly by score (rounded to 1e-6 for permutation stability)
            best_by_key: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
            for item in pairs_out:
                key = (item["kind"], item["i"], item["j"])
                if key not in best_by_key or item["score"] > best_by_key[key]["score"]:
                    best_by_key[key] = item
            pairs_out = sorted(best_by_key.values(), key=lambda z: z["score"], reverse=True)[:max_pairs]

        if include_triples and d >= 3:
            # Conditioned 2nd-moment matrix Delta_H^(k) = S^T diag(r_unit * s_k) S across ALL d <= 80!
            # Exact for ALL C(d, 3) 3-way zero-marginal parity interactions in < 15 ms!
            cols_t = self._select_equivariant_coord_subset(r_tr - float(np.mean(r_tr)), max_coords=80)
            mt = len(cols_t)
            S_all = np.where(X_scr[:, cols_t] > 0.0, 1.0, -1.0)
            inv_sqrt_n = 1.0 / math.sqrt(max(n, 1))
            tri_cands: List[Tuple[float, int, int, int]] = []
            # Each slice k tests pairs (a, b) with a < b < k -> covers EVERY triple (a, b, k) ONCE!
            for k_loc in range(2, mt):
                w_k = r_unit * S_all[:, k_loc]  # (n,)
                S_sub = S_all[:, :k_loc]        # (n, k_loc)
                # Vectorized exact centered dot product (approx unit-norm S_a*S_b*S_k, exact refined below!)
                H_k = (S_sub.T @ (w_k[:, None] * S_sub)) * inv_sqrt_n  # (k_loc, k_loc)
                iu_k, ju_k = np.triu_indices(k_loc, k=1)
                approx_c = np.abs(H_k[iu_k, ju_k])
                cand_idx = np.flatnonzero(approx_c >= triple_corr_floor * 0.80)
                for c_i in cand_idx:
                    a_loc, b_loc = int(iu_k[c_i]), int(ju_k[c_i])
                    # Exact centered Pearson correlation for this triple
                    z3 = S_all[:, a_loc] * S_all[:, b_loc] * S_all[:, k_loc]
                    zc = z3 - float(np.mean(z3))
                    zn = float(np.linalg.norm(zc))
                    if zn > 1e-8:
                        c3 = abs(float(np.dot(zc, r_unit) / zn))
                        if c3 >= triple_corr_floor:
                            tri_sorted = sorted([int(cols_t[a_loc]), int(cols_t[b_loc]), int(cols_t[k_loc])])
                            tri_cands.append((round(c3, 6), tri_sorted[0], tri_sorted[1], tri_sorted[2]))
            tri_cands.sort(key=lambda t: t[0], reverse=True)
            for c3, i_c, j_c, k_c in tri_cands[:max_triples]:
                triples_out.append({
                    "i": i_c,
                    "j": j_c,
                    "k": k_c,
                    "kind": "xor3",
                    "score": round(c3 * 6.0, 6),
                    "corr": round(c3, 6),
                })

        return pairs_out, triples_out

    def _discover_train_correlated_pairs(self, corr_thresh: float = 0.75) -> List[Dict[str, Any]]:
        """Unsupervised correlation discovery strictly on X_train (zero labels, zero val/test!)."""
        Xc = self.X_train - np.mean(self.X_train, axis=0, keepdims=True)
        sd = np.maximum(np.std(Xc, axis=0, keepdims=True), 1e-8)
        Xn = Xc / sd
        C = (Xn.T @ Xn) / max(len(self.X_train), 1)
        out: List[Dict[str, Any]] = []
        for i in range(self.n_features):
            for j in range(i + 1, self.n_features):
                r = float(C[i, j])
                if abs(r) >= corr_thresh:
                    out.append({"i": i, "j": j, "corr": round(r, 4)})
        out.sort(key=lambda d: abs(d["corr"]), reverse=True)
        return out[:8]

    def _compute_train_scale(self, spec: FeatureSpec) -> float:
        if spec.feature_id in self._feature_scales:
            return self._feature_scales[spec.feature_id]
        if spec.kind == "corr_diff":
            raw = 0.5 * (self.X_train[:, spec.indices[0]] - self.X_train[:, spec.indices[1]])
            sc = float(np.std(raw)) + 1e-8
        elif spec.kind == "corr_sum":
            raw = 0.5 * (self.X_train[:, spec.indices[0]] + self.X_train[:, spec.indices[1]])
            sc = float(np.std(raw)) + 1e-8
        else:
            sc = 1.0
        self._feature_scales[spec.feature_id] = sc
        return sc

    def _sanitize_X(self, X: np.ndarray) -> np.ndarray:
        """Replace NaN/inf inputs with train-only per-column medians (BUG-017 fix, zero leakage!)."""
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if np.all(np.isfinite(X2)):
            return X2
        out = X2.copy()
        bad = ~np.isfinite(out)
        if out.shape[1] == len(self._train_col_medians):
            _, cols = np.nonzero(bad)
            out[bad] = self._train_col_medians[cols]
        else:
            out[bad] = 0.0
        return out

    def _build_design(self, X: np.ndarray, features: Sequence[FeatureSpec]) -> np.ndarray:
        n = len(X)
        if not features:
            return np.ones((n, 1), dtype=np.float64)
        cache = None
        if X is self.X_train:
            cache = self._col_cache_tr
        elif X is self.X_val:
            cache = self._col_cache_va
        cols = []
        for sp in features:
            if cache is not None and sp.feature_id in cache:
                col_v = cache[sp.feature_id]
            else:
                sc = self._compute_train_scale(sp)
                col_v = eval_feature_spec(sp, X, train_stats={"scale": sc})
                if cache is not None:
                    cache[sp.feature_id] = col_v
            cols.append(col_v[:, None])
        cols.append(np.ones((n, 1), dtype=np.float64))
        return np.concatenate(cols, axis=1)

    def _fit_logistic_readout(
        self,
        features: Sequence[FeatureSpec],
        ridge_alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float, np.ndarray]:
        """Pure-NumPy L2-regularized damped Newton-Raphson logistic readout with backtracking
        line search for binary `{0, 1}` targets (BUG-001 fix; never penalizes intercept)."""
        lam = max(1e-6, float(self.strategy.get("ridge_alpha", 1e-2) if ridge_alpha is None else ridge_alpha))
        A = self._build_design(self.X_train, features)
        n, p = A.shape
        y = self.y_train
        coef = np.zeros(p, dtype=np.float64)
        p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        coef[-1] = math.log(p_bar / (1.0 - p_bar))
        reg = lam * np.eye(p, dtype=np.float64)
        reg[-1, -1] = 0.0  # never penalize intercept

        def _obj(b_vec: np.ndarray) -> float:
            eta = np.clip(A @ b_vec, -35.0, 35.0)
            ll = float(np.sum(np.maximum(eta, 0.0) + np.log1p(np.exp(-np.abs(eta))) - y * eta))
            pen = 0.5 * lam * float(np.dot(b_vec[:-1], b_vec[:-1])) if p > 1 else 0.0
            return ll + pen

        cur_obj = _obj(coef)
        H = reg + 1e-6 * np.eye(p, dtype=np.float64)
        for _ in range(25):
            eta = np.clip(A @ coef, -35.0, 35.0)
            prob = 1.0 / (1.0 + np.exp(-eta))
            wt = np.maximum(prob * (1.0 - prob), 1e-6)
            grad = A.T @ (prob - y) + reg @ coef
            H = (A.T * wt[None, :]) @ A + reg + 1e-8 * np.eye(p, dtype=np.float64)
            try:
                step_dir = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step_dir = np.linalg.lstsq(H, grad, rcond=None)[0]
            if float(np.max(np.abs(step_dir))) < 1e-7:
                break
            alpha_ls = 1.0
            accepted_ls = False
            for _ls in range(10):
                cand = coef - alpha_ls * step_dir
                cand_obj = _obj(cand)
                if cand_obj <= cur_obj + 1e-12:
                    coef = cand
                    cur_obj = cand_obj
                    accepted_ls = True
                    break
                alpha_ls *= 0.5
            if not accepted_ls:
                break

        prob_f = _sigmoid_clip(A @ coef)
        brier_std = math.sqrt(max(float(np.mean((y - prob_f) ** 2)), 1e-8))
        wt_fin = np.maximum(prob_f * (1.0 - prob_f), 1e-6)
        H_fin = (A.T * wt_fin[None, :]) @ A + reg + 1e-8 * np.eye(p, dtype=np.float64)
        try:
            cov_inv = np.linalg.inv(H_fin + 1e-9 * np.eye(p, dtype=np.float64))
        except np.linalg.LinAlgError:
            cov_inv = np.linalg.pinv(H_fin)
        return coef[:-1], float(coef[-1]), brier_std, cov_inv

    def _odd_primitives_active(self) -> bool:
        """Check whether off-beaten-path odd primitives (`lorentzian`, `frac_sawtooth`,
        `hyperbolic_sqrt`, `oblique_cancel`, `xor4`) are explicitly toggled on or awakened on stall."""
        flag = self.strategy.get("enable_odd_primitives", False)
        if flag is True:
            return True
        if flag == "on_demand" or self.strategy.get("rich_primitives") == "visionary":
            if self.stall_streak >= 1 or self.round_idx >= 2:
                y_fit = self._fit_target_train()
                r_fit = self._working_residual_train()
                if (float(np.var(r_fit)) / (float(np.var(y_fit)) + 1e-12)) > 0.04 or self.stall_streak >= 1:
                    return True
        return False

    def _screen_odd_primitives(self, r_c: np.ndarray, r_n: float) -> List[FeatureSpec]:
        """Screen non-textbook / visionary odd primitives strictly on `(X_train, r_c)` (zero val peeking!)."""
        d = self.n_features
        scored: List[Tuple[float, FeatureSpec]] = []

        def _sc(v: np.ndarray) -> float:
            if not np.all(np.isfinite(v)):
                return 0.0
            vc = v - float(np.mean(v))
            vn = float(np.linalg.norm(vc))
            return 0.0 if vn <= 1e-8 else abs(float(np.dot(vc, r_c) / (vn * r_n)))

        top_r_idx = np.argsort(np.abs(r_c))[::-1][:10]
        # 1. Lorentzian peaks, fractional-part sawtooths, and hyperbolic dispersion sqrt(1+(s*x)^2)
        freq_grid = np.linspace(0.5, 6.0, 56)
        for j in range(d):
            if not self._train_is_continuous[j]:
                continue
            xj = self.X_train[:, j]
            sdj = float(np.std(xj))
            if sdj <= 1e-8:
                continue
            # 1a. Narrow Lorentzian resonance (peak-anchored on train residuals)
            centers = sorted({round(float(xj[k]), 3) for k in top_r_idx[:4]})
            widths = [round(sdj * f, 4) for f in (0.06, 0.12, 0.25)]
            best_l = (0.0, 0.0, 1.0)
            for c0 in centers:
                for w0 in widths:
                    if w0 <= 1e-6:
                        continue
                    v = 1.0 / (1.0 + ((xj - c0) / w0) ** 2)
                    s_v = _sc(v)
                    if s_v > best_l[0]:
                        best_l = (s_v, c0, w0)
            if best_l[0] >= 0.14:
                scored.append((round(best_l[0], 6), make_feature_spec(
                    "lorentzian", [j], params={"center": best_l[1], "width": best_l[2]}, origin="odd_visionary"
                )))
            # 1b. Stroboscopic sawtooth `frac(freq * x_j)`
            best_f = (0.0, 1.0)
            for fr in freq_grid:
                z = fr * xj
                s_v = _sc(z - np.floor(z))
                if s_v > best_f[0]:
                    best_f = (s_v, float(fr))
            if best_f[0] >= 0.18:
                scored.append((round(best_f[0], 6), make_feature_spec(
                    "frac_sawtooth", [j], params={"freq": round(best_f[1], 2)}, origin="odd_visionary"
                )))
            # 1c. Hyperbolic dispersion `sqrt(1 + (scale * (x_j - center))^2)`:
            #     center=0 catches relativistic/Ising crossovers; center=median/mean catches
            #     U-shaped homeostasis / Goldilocks clinical & ecological risk curves!
            best_h = (0.0, 1.0, 0.0)
            c_cands = [0.0]
            med_j = round(float(np.median(xj)), 3)
            if abs(med_j) > 0.25 * sdj:
                c_cands.append(med_j)
                # Also check 30th/70th percentile centers for asymmetric U-shaped valleys
                c_cands.append(round(float(np.quantile(xj, 0.35)), 3))
                c_cands.append(round(float(np.quantile(xj, 0.65)), 3))
            for c0 in sorted(set(c_cands)):
                dx_c = xj - c0
                # Scale candidates: dimensionless unit scales (for c0=0) AND std-normalized scales (for raw units!)
                sc_list = (0.5, 1.0, 1.5, 2.0, 3.0) if abs(c0) < 1e-9 else (
                    round(0.5 / sdj, 4), round(1.0 / sdj, 4), round(2.0 / sdj, 4),
                )
                for sc_v in sc_list:
                    if sc_v <= 1e-8:
                        continue
                    s_v = _sc(np.sqrt(1.0 + (sc_v * dx_c) ** 2))
                    if s_v > best_h[0]:
                        best_h = (s_v, sc_v, c0)
            if best_h[0] >= 0.10:
                p_h = {"scale": best_h[1]} if abs(best_h[2]) < 1e-9 else {"scale": best_h[1], "center": best_h[2]}
                scored.append((round(best_h[0], 6), make_feature_spec(
                    "hyperbolic_sqrt", [j], params=p_h, origin="odd_visionary"
                )))

        # 2. F48 Oblique common-mode cancellation on ultra-correlated pairs (|corr| > 0.95)
        Xc = self.X_train - np.mean(self.X_train, axis=0, keepdims=True)
        for p_info in self._correlated_pairs_cache:
            if abs(float(p_info["corr"])) < 0.95:
                continue
            ci, cj = int(p_info["i"]), int(p_info["j"])
            alpha_ij = float(np.dot(Xc[:, ci], Xc[:, cj]) / (np.dot(Xc[:, cj], Xc[:, cj]) + 1e-12))
            diff_tr = self.X_train[:, ci] - alpha_ij * self.X_train[:, cj]
            sd_d = float(np.std(diff_tr))
            if sd_d <= 1e-10:
                continue
            dn = diff_tr / sd_d
            s1, s2 = _sc(dn), _sc(dn ** 2)
            if s1 >= 0.12:
                scored.append((round(s1, 6), make_feature_spec(
                    "oblique_cancel", [ci, cj], params={"alpha": round(alpha_ij, 6), "scale": sd_d}, origin="odd_visionary"
                )))
            if s2 >= 0.12:
                scored.append((round(s2, 6), make_feature_spec(
                    "oblique_cancel_sq", [ci, cj], params={"alpha": round(alpha_ij, 6), "scale": sd_d}, origin="odd_visionary"
                )))

        # 3. F34 Warp-11 4-way zero-marginal sign parity `xor4` (for moderate d <= 16)
        if 4 <= d <= 16:
            nonconst = [j for j in range(d) if float(np.std(self.X_train[:, j])) > 1e-8]
            if 4 <= len(nonconst) <= 14:
                S_sgn = np.where(self.X_train > 0.0, 1.0, -1.0)
                best_q = (0.0, None)
                for q in itertools.combinations(nonconst, 4):
                    v = S_sgn[:, q[0]] * S_sgn[:, q[1]] * S_sgn[:, q[2]] * S_sgn[:, q[3]]
                    s_v = _sc(v)
                    if s_v > best_q[0]:
                        best_q = (s_v, q)
                if best_q[0] >= 0.20 and best_q[1] is not None:
                    scored.append((round(best_q[0], 6), make_feature_spec("xor4", list(best_q[1]), origin="odd_visionary")))

        scored.sort(key=lambda t: t[0], reverse=True)
        out: List[FeatureSpec] = []
        seen_o: set = set()
        for _sv, sp_o in scored:
            if sp_o.feature_id not in seen_o:
                out.append(sp_o)
                seen_o.add(sp_o.feature_id)
        return out

    def _rich_flag_active(self, key: str) -> bool:
        """Check whether a rich-primitive family (`enable_log_lens`, `enable_composition`,
        `enable_periodic`) is explicitly enabled OR awakened on-demand via `rich_primitives`."""
        if bool(self.strategy.get(key, False)):
            return True
        rp = self.strategy.get("rich_primitives", False)
        if rp is True:
            return True
        if rp == "on_demand":
            # Wake up automatically once base search stalls or residual variance remains substantial!
            if self.stall_streak >= 1 or self.round_idx >= 2:
                y_fit = self._fit_target_train()
                r_fit = self._working_residual_train()
                var_y = float(np.var(y_fit)) + 1e-12
                if (float(np.var(r_fit)) / var_y) > 0.04 or self.stall_streak >= 1:
                    return True
        return False

    def _fit_target_train(self) -> np.ndarray:
        if self.target_chart == "log":
            return np.log(np.maximum(self.y_train, 1e-12))
        return self.y_train

    def _working_residual_train(self) -> np.ndarray:
        """Residual in the active chart's working space (log-space for `log`, raw space for `raw`)."""
        if self.target_chart == "log":
            A = self._build_design(self.X_train, self.active_features)
            coef = np.concatenate([self.weights_, np.array([self.bias_], dtype=np.float64)])
            z_hat = A @ coef
            return np.log(np.maximum(self.y_train, 1e-12)) - z_hat
        return self.y_train - self.predict(self.X_train).mean

    def _fit_ridge(
        self,
        features: Sequence[FeatureSpec],
        ridge_alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float, np.ndarray]:
        if self._is_binary_target:
            return self._fit_logistic_readout(features, ridge_alpha=ridge_alpha)
        lam = float(self.strategy.get("ridge_alpha", 1e-2) if ridge_alpha is None else ridge_alpha)
        y_fit = self._fit_target_train()
        A = self._build_design(self.X_train, features)
        p = A.shape[1]
        k = p - 1
        # Uniformly scale-invariant ridge via exact affine standardization S (BUG-007 fix!):
        # prevents multiplying a column by a constant `c` from gaming the L2 penalty AND keeps
        # heterogeneous raw physical units (10^-4..10^4) numerically well-conditioned!
        robust = self.strategy.get("robust_loss") in ("student_t", "huber")
        nu = float(self.strategy.get("robust_df", 3.0))
        if k >= 1:
            means = np.mean(A[:, :k], axis=0)
            stds = np.std(A[:, :k], axis=0)
            stds = np.where(stds < 1e-8, 1.0, stds)
            A_std = np.empty_like(A)
            A_std[:, :k] = (A[:, :k] - means[None, :]) / stds[None, :]
            A_std[:, -1] = 1.0
            reg = lam * np.eye(p, dtype=np.float64)
            reg[-1, -1] = 0.0
            if robust:
                # Heavy-tailed Student-t IRLS readout (BUG-015 fix: immune to 50-sigma spikes!)
                coef_std = np.zeros(p, dtype=np.float64)
                coef_std[-1] = float(np.median(y_fit))
                G_std = A_std.T @ A_std + reg
                for _ in range(10):
                    r_cur = y_fit - A_std @ coef_std
                    mad = max(1.4826 * float(np.median(np.abs(r_cur - float(np.median(r_cur))))), 1e-4)
                    w_i = (nu + 1.0) / (nu + (r_cur / mad) ** 2)
                    G_std = (A_std.T * w_i[None, :]) @ A_std + reg + 1e-9 * np.eye(p)
                    coef_std = np.linalg.solve(G_std, A_std.T @ (w_i * y_fit))
                cov_inv_std = np.linalg.inv(G_std + 1e-9 * np.eye(p))
            else:
                G_std = A_std.T @ A_std + reg
                coef_std = np.linalg.solve(G_std, A_std.T @ y_fit)
                cov_inv_std = np.linalg.inv(G_std + 1e-9 * np.eye(p))
            S = np.zeros((p, p), dtype=np.float64)
            for j in range(k):
                S[j, j] = 1.0 / stds[j]
                S[-1, j] = -means[j] / stds[j]
            S[-1, -1] = 1.0
            coef = S @ coef_std
            cov_inv = S @ cov_inv_std @ S.T
            resid_tr = y_fit - A_std @ coef_std
        else:
            reg = lam * np.eye(p, dtype=np.float64)
            reg[-1, -1] = 0.0  # never penalize intercept
            if robust:
                med_y = float(np.median(y_fit))
                coef = np.array([med_y], dtype=np.float64)
                resid_tr = y_fit - med_y
                G = A.T @ A + reg
                cov_inv = np.linalg.inv(G + 1e-9 * np.eye(p))
            else:
                G = A.T @ A + reg
                coef = np.linalg.solve(G, A.T @ y_fit)
                resid_tr = y_fit - A @ coef
                cov_inv = np.linalg.inv(G + 1e-9 * np.eye(p))
        if robust:
            mad_tr = max(1.4826 * float(np.median(np.abs(resid_tr - float(np.median(resid_tr))))), 1e-4)
            return coef[:-1], float(coef[-1]), mad_tr, cov_inv
        dof = max(1, len(y_fit) - p)
        s2 = float(np.sum(resid_tr ** 2) / dof)
        return coef[:-1], float(coef[-1]), math.sqrt(max(s2, 1e-8)), cov_inv

    def _refit_model(self) -> None:
        w, b, rstd, cinv = self._fit_ridge(self.active_features)
        self.weights_ = w
        self.bias_ = b
        self.resid_std_ = rstd
        self.cov_inv_ = cinv

    def _predict_with_params(
        self,
        X: np.ndarray,
        features: Sequence[FeatureSpec],
        weights: np.ndarray,
        bias: float,
        resid_std: float,
        cov_inv: np.ndarray,
    ) -> Prediction:
        X2 = self._sanitize_X(X)
        A = self._build_design(X2, features)
        coef = np.concatenate([weights, np.array([bias], dtype=np.float64)])
        raw = A @ coef
        if self._is_binary_target:
            probs = _sigmoid_clip(raw)
            aleat = probs * (1.0 - probs)
            logit_v = np.maximum(0.0, np.einsum("ij,jk,ik->i", A, cov_inv, A))
            param_v = (aleat ** 2) * logit_v
            tot_std = np.sqrt(np.maximum(aleat + param_v, 1e-12))
            return Prediction(
                mean=probs,
                probs=probs,
                uncertainty=UncertaintyEstimate(
                    total_std=tot_std,
                    aleatoric_var=aleat,
                    parameter_var=param_v,
                ),
            )
        if self.target_chart == "log":
            z_hat = raw
            aleat_z = np.full(len(X2), resid_std ** 2, dtype=np.float64)
            param_z = np.maximum(0.0, (resid_std ** 2) * np.einsum("ij,jk,ik->i", A, cov_inv, A))
            tot_var_z = np.minimum(aleat_z + param_z, 16.0)
            mean = np.exp(np.clip(z_hat + 0.5 * aleat_z, -30.0, 30.0))
            tot_var_y = (mean ** 2) * np.maximum(np.exp(tot_var_z) - 1.0, 1e-10)
            aleat_y = (mean ** 2) * np.maximum(np.exp(np.minimum(aleat_z, 16.0)) - 1.0, 1e-10)
            param_y = np.maximum(0.0, tot_var_y - aleat_y)
            return Prediction(
                mean=mean,
                uncertainty=UncertaintyEstimate(
                    total_std=np.sqrt(tot_var_y),
                    aleatoric_var=aleat_y,
                    parameter_var=param_y,
                ),
            )
        mean = raw
        aleat = np.full(len(X2), resid_std ** 2, dtype=np.float64)
        # Exact predictive parameter variance: sigma^2 * a^T (A^T A + lam I)^{-1} a
        param_v = np.maximum(0.0, (resid_std ** 2) * np.einsum("ij,jk,ik->i", A, cov_inv, A))
        tot_std = np.sqrt(aleat + param_v)
        return Prediction(
            mean=mean,
            uncertainty=UncertaintyEstimate(
                total_std=tot_std,
                aleatoric_var=aleat,
                parameter_var=param_v,
            ),
        )

    def _model_bits(self, features: Sequence[FeatureSpec]) -> float:
        # Structural bits + 4 bits per free symbolic coefficient (1.0 bit per ridge-shrunk
        # warm-start basis member, since nested ridge block selection is taxed via Kraft!)
        # plus +4 bits chart overhead for the opt-in log lens.
        chart_bits = 4.0 if self.target_chart == "log" else 0.0
        total = chart_bits
        for sp in features:
            param_bits = 1.0 if sp.origin == "warm_start_ridge_basis" else 4.0
            total += float(sp.struct_bits) + param_bits
        return float(total)

    def _evaluate_mdl_splits(
        self,
        features: Sequence[FeatureSpec],
        weights: np.ndarray,
        bias: float,
        resid_std: float,
        cov_inv: np.ndarray,
    ) -> Dict[str, float]:
        A_va = self._build_design(self.X_val, features)
        coef = np.concatenate([weights, np.array([bias], dtype=np.float64)])
        raw_va = A_va @ coef
        if self._is_binary_target:
            pred_va = _sigmoid_clip(raw_va)
        elif self.target_chart == "log":
            pred_va = np.exp(np.clip(raw_va + 0.5 * (resid_std ** 2), -30.0, 30.0))
        else:
            pred_va = raw_va
        m_bits = self._model_bits(features)
        y_sc, p_sc = self.y_val[self._val_screen_idx], pred_va[self._val_screen_idx]
        y_cf, p_cf = self.y_val[self._val_confirm_idx], pred_va[self._val_confirm_idx]
        robust = (self.strategy.get("robust_loss") in ("student_t", "huber")) and (not self._is_binary_target) and (self.target_chart == "raw")
        if self._is_binary_target:
            nll_sc = _bernoulli_nll_bits(y_sc, p_sc)
            nll_cf = _bernoulli_nll_bits(y_cf, p_cf)
            nll_all = _bernoulli_nll_bits(self.y_val, pred_va)
        elif self.target_chart == "log":
            nll_sc = _log_normal_raw_y_nll_bits(y_sc, raw_va[self._val_screen_idx])
            nll_cf = _log_normal_raw_y_nll_bits(y_cf, raw_va[self._val_confirm_idx])
            nll_all = _log_normal_raw_y_nll_bits(self.y_val, raw_va)
        elif robust:
            nu = float(self.strategy.get("robust_df", 3.0))
            nll_sc = _student_t_profile_nll_bits(y_sc, p_sc, df=nu)
            nll_cf = _student_t_profile_nll_bits(y_cf, p_cf, df=nu)
            nll_all = _student_t_profile_nll_bits(self.y_val, pred_va, df=nu)
        else:
            nll_sc = _gaussian_profile_nll_bits(y_sc, p_sc)
            nll_cf = _gaussian_profile_nll_bits(y_cf, p_cf)
            nll_all = _gaussian_profile_nll_bits(self.y_val, pred_va)
        return {
            "model_bits": m_bits,
            "val_screen_mdl_bits": m_bits + nll_sc,
            "val_confirm_mdl_bits": m_bits + nll_cf,
            "val_all_mdl_bits": m_bits + nll_all,
            "val_screen_rmse": _robust_scale_err(y_sc, p_sc) if robust else float(math.sqrt(float(np.mean((y_sc - p_sc) ** 2)))),
            "val_confirm_rmse": _robust_scale_err(y_cf, p_cf) if robust else float(math.sqrt(float(np.mean((y_cf - p_cf) ** 2)))),
            "val_all_rmse": _robust_scale_err(self.y_val, pred_va) if robust else float(math.sqrt(float(np.mean((self.y_val - pred_va) ** 2)))),
        }

    # ------------------------------------------------------------------
    # Pure `san.core.Predictor`, `HasRules`, `HasDescriptionLength`
    # ------------------------------------------------------------------
    def predict(self, X: Any) -> Prediction:
        """Pure prediction (zero state mutation, zero label access)."""
        return self._predict_with_params(
            np.atleast_2d(np.asarray(X, dtype=np.float64)),
            self.active_features,
            self.weights_,
            self.bias_,
            self.resid_std_,
            self.cov_inv_,
        )

    def get_rules(self) -> List[Rule]:
        out: List[Rule] = []
        for idx, sp in enumerate(self.active_features):
            w = float(self.weights_[idx]) if idx < len(self.weights_) else 0.0
            out.append(
                Rule(
                    rule_id=sp.feature_id,
                    kind=sp.kind,
                    description=f"{sp.kind}{sp.indices} (w={w:+.3f}, origin={sp.origin})",
                    spec={"indices": list(sp.indices), "params": dict(sp.params)},
                    polarity=+1 if w >= 0.0 else -1,
                    weight=w,
                    description_length=DescriptionLength(struct_bits=sp.struct_bits, param_bits=4.0),
                    provenance=Provenance(origin=sp.origin, op="session_accept"),
                )
            )
        return out

    def description_length(self, data: Any = None) -> DescriptionLength:
        chart_bits = 4.0 if self.target_chart == "log" else 0.0
        sb = float(chart_bits + sum(sp.struct_bits for sp in self.active_features))
        pb = float(4.0 * len(self.active_features))
        nll = None
        if data is not None and isinstance(data, tuple) and len(data) == 2:
            Xd, yd = data
            yd_arr = np.asarray(yd, dtype=np.float64).ravel()
            if self._is_binary_target:
                pred = self.predict(Xd)
                nll = _bernoulli_nll_bits(yd_arr, pred.probs if pred.probs is not None else pred.mean)
            elif self.target_chart == "log":
                A = self._build_design(np.atleast_2d(np.asarray(Xd, dtype=np.float64)), self.active_features)
                coef = np.concatenate([self.weights_, np.array([self.bias_], dtype=np.float64)])
                nll = _log_normal_raw_y_nll_bits(yd_arr, A @ coef)
            else:
                pred = self.predict(Xd)
                nll = _gaussian_profile_nll_bits(yd_arr, pred.mean)
        return DescriptionLength(struct_bits=sb, param_bits=pb, data_nll_bits=nll)

    def evaluate_test(
        self,
        X_test: Any,
        y_test: Any,
        *,
        rare_mask: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Read-only F45 multi-metric evaluation on untouched test data (NEVER seen by advisers)."""
        return evaluate_predictor_f45(
            self,
            X_test,
            y_test,
            rare_mask=rare_mask,
            cat_threshold=self.cat_threshold,
            task="binary" if self._is_binary_target else "regression",
        )

    # ------------------------------------------------------------------
    # Between-Round Steering, Inspection & Question Formulation
    # ------------------------------------------------------------------
    def update_strategy(self, **kwargs: Any) -> Dict[str, Any]:
        allowed_keys = {
            "stage", "warp", "warp_type", "interaction_order",
            "ridge_alpha", "max_candidates", "max_accept_per_round",
            "gate_mode", "max_stall_rounds", "pair_corr_floor", "enable_hinge_pairs",
            "enable_log_lens", "enable_composition", "enable_periodic",
            "enable_odd_primitives", "enable_prune_replace", "rich_primitives", "univariate_nl_corr_floor",
            "robust_loss", "robust_df",
        }
        for k, v in kwargs.items():
            if k not in allowed_keys:
                raise ValueError(f"Unknown strategy key {k!r}; allowed={sorted(allowed_keys)}")
            if k == "interaction_order":
                v = int(np.clip(int(v), 1, 3))
            elif k == "warp":
                v = int(np.clip(int(v), 0, 11))
            elif k == "ridge_alpha":
                v = float(max(1e-6, min(100.0, float(v))))
            elif k == "max_candidates":
                v = int(max(4, min(500, int(v))))
            elif k == "robust_loss":
                if v is not None:
                    v = str(v).lower()
                    if v not in ("l2", "student_t", "none"):
                        raise ValueError(f"robust_loss must be None, 'l2', or 'student_t', got {v!r}")
                    if v in ("l2", "none"):
                        v = None
            elif k == "robust_df":
                v = float(np.clip(float(v), 1.5, 100.0))
            self.strategy[k] = v
        return dict(self.strategy)

    def update_prior(self, prior: Any) -> StructurePrior:
        self.prior = StructurePrior.from_spec(prior) or StructurePrior()
        if self.prior.interaction_order is not None:
            self.strategy["interaction_order"] = int(np.clip(self.prior.interaction_order, 1, 3))
        return self.prior

    def add_eki_candidates(self, specs: Sequence[Any]) -> List[str]:
        existing = {sp.feature_id for sp in self.eki_candidates}
        added: List[str] = []
        for item in specs:
            if isinstance(item, FeatureSpec):
                sp = item
            elif isinstance(item, dict):
                sp = make_feature_spec(
                    kind=str(item.get("kind", "eki_product")),
                    indices=item["indices"],
                    params=item.get("params"),
                    origin=str(item.get("origin", "eki")),
                )
            else:
                raise TypeError(f"Expected FeatureSpec or dict, got {type(item).__name__}")
            if any(i < 0 or i >= self.n_features for i in sp.indices):
                raise ValueError(f"EKI candidate indices out of bounds for d={self.n_features}: {sp.indices}")
            if sp.feature_id not in existing:
                self.eki_candidates.append(sp)
                existing.add(sp.feature_id)
                added.append(sp.feature_id)
        return added

    def pause(self, reason: str = "user_pause") -> None:
        self.status = "PAUSED"
        self.intervention_log.append(
            InterventionRecord(
                round_idx=self.round_idx,
                advice_id=f"ctrl_{uuid.uuid4().hex[:8]}",
                adviser_name="session_control",
                adviser_kind="custom",
                category="pause_or_rollback",
                rationale=reason,
                actions=[{"action_type": "pause", "params": {"reason": reason}}],
                safety_passed=True,
                decision="applied_strategy",
                notes="session paused",
            )
        )

    def resume(self) -> None:
        if self.status in ("PAUSED", "AWAITING_HUMAN"):
            self.status = "READY"
            self.pending_human_question = None

    def submit_advice(self, advice: Advice) -> Tuple[bool, str]:
        """Validate & queue advice (from human, external orchestrator, or ask/tell loop)."""
        safe, reason = validate_advice_safety(advice, n_features=self.n_features)
        if not safe:
            self.intervention_log.append(
                InterventionRecord(
                    round_idx=self.round_idx,
                    advice_id=advice.advice_id,
                    adviser_name=advice.adviser_name,
                    adviser_kind=advice.adviser_kind,
                    category=advice.category,
                    rationale=advice.rationale,
                    actions=[a.to_dict() for a in advice.actions],
                    safety_passed=False,
                    decision="safety_blocked",
                    wall_seconds=advice.wall_seconds,
                    cost_usd=advice.cost_usd,
                    tokens_used=advice.tokens_used,
                    notes=reason,
                )
            )
            return False, reason
        self.pending_advice_queue.append(advice)
        # Charge manually submitted advice cost/tokens/wall consistently into expenditure accounting
        if advice.cost_usd > 0.0 or advice.tokens_used > 0 or advice.wall_seconds > 0.0:
            self.budget.adviser_budget.record_spend(
                calls=0,
                wall_seconds=advice.wall_seconds,
                cost_usd=advice.cost_usd,
                tokens=advice.tokens_used,
            )
        if self.status == "AWAITING_HUMAN":
            self.status = "READY"
            self.pending_human_question = None
        return True, "queued"

    def intervene(self, advice: Advice) -> Tuple[bool, str]:
        """Alias for `submit_advice(advice)` to inject between-round interventions."""
        return self.submit_advice(advice)

    def tell(self, advice: Advice) -> Tuple[bool, str]:
        """Optuna-style `tell(advice)` submitting external advice before the next round."""
        return self.submit_advice(advice)

    def ask(self, X_pool: Optional[Any] = None) -> Dict[str, Any]:
        """Optuna-style `ask()` returning current state inspection & structured `Question`s."""
        questions = self.formulate_questions(X_pool=X_pool)
        ctx = self.inspect()
        ctx["questions"] = [q.to_dict() for q in questions]
        return ctx

    def inspect(self) -> Dict[str, Any]:
        """Return a JSON-serializable inspection snapshot STRICTLY ISOLATED from `val_confirm` and test data!

        Only `val_screen` metrics are ever exposed to advisers or external inspection loops,
        preventing adaptive leakage into the independent `val_confirm` acceptance split.
        """
        pred_sc = self.predict(self.X_val[self._val_screen_idx])
        y_sc = self.y_val[self._val_screen_idx]
        f45_sc = evaluate_predictor_f45(
            self, self.X_val[self._val_screen_idx], y_sc,
            cat_threshold=self.cat_threshold, task=self.task,
        )
        splits = self._evaluate_mdl_splits(
            self.active_features, self.weights_, self.bias_, self.resid_std_, self.cov_inv_
        )
        screen_only_splits = {
            "model_bits": splits["model_bits"],
            "val_screen_mdl_bits": splits["val_screen_mdl_bits"],
            "val_screen_rmse": splits["val_screen_rmse"],
        }
        nonlin_indices = sorted({int(i) for sp in self.active_features if sp.kind != "linear" for i in sp.indices})
        all_active_indices = sorted({int(i) for sp in self.active_features for i in sp.indices})
        last_adv_rej = bool(
            self.intervention_log and self.intervention_log[-1].decision in ("rejected_gate", "rejected")
        )
        # Lightweight strictly train-only heavy-tail summary (for F44 auto-detection; zero val_confirm access!)
        r_tr_ht = self.y_train - self.predict(self.X_train).mean
        ht_max_z, ht_kurt, ht_q99_mad = 0.0, 0.0, 0.0
        for arr_ht in (self.X_train, r_tr_ht[:, None]):
            a2 = np.atleast_2d(arr_ht)
            if len(a2) >= 20:
                med = np.median(a2, axis=0, keepdims=True)
                mad = np.median(np.abs(a2 - med), axis=0, keepdims=True) * 1.4826
                valid_m = (mad > 1e-8).ravel()
                if np.any(valid_m):
                    z_rob = np.abs(a2[:, valid_m] - med[:, valid_m]) / mad[:, valid_m]
                    ht_max_z = max(ht_max_z, float(np.max(z_rob)))
                    ht_q99_mad = max(ht_q99_mad, float(np.max(np.quantile(z_rob, 0.99, axis=0))))
                    sd_c = np.std(a2[:, valid_m], axis=0, keepdims=True)
                    valid_s = (sd_c > 1e-8).ravel()
                    if np.any(valid_s):
                        sub_s = a2[:, valid_m][:, valid_s]
                        z_std = (sub_s - np.mean(sub_s, axis=0, keepdims=True)) / sd_c[:, valid_s]
                        ht_kurt = max(ht_kurt, float(np.max(np.mean(z_std ** 4, axis=0) - 3.0)))
        return {
            "session_id": self.session_id,
            "task": self.task,
            "status": self.status,
            "round_idx": self.round_idx,
            "n_features": self.n_features,
            "active_feature_ids": [sp.feature_id for sp in self.active_features],
            "active_feature_indices": nonlin_indices if nonlin_indices else all_active_indices,
            "rejected_feature_ids": sorted(self._rejected_ids),
            "active_features": [sp.to_dict() for sp in self.active_features],
            "strategy": dict(self.strategy),
            "prior": self.prior.to_dict(),
            "eki_candidate_ids": [sp.feature_id for sp in self.eki_candidates],
            "val_metrics": f45_sc,
            "mdl_splits": screen_only_splits,
            "correlated_pairs": list(self._correlated_pairs_cache),
            "max_abs_z": round(ht_max_z, 4),
            "excess_kurtosis": round(ht_kurt, 4),
            "q99_to_mad_ratio": round(ht_q99_mad, 4),
            "stall_streak": self.stall_streak,
            "stalled": bool(self.stall_streak >= 1),
            "last_advice_rejected": last_adv_rej,
            "cumulative_candidates_tested": self.cumulative_candidates_tested,
            "budget": self.budget.to_dict(),
            "n_interventions": len(self.intervention_log),
            "checkpoints": sorted(self._checkpoints.keys()),
            "mean_pred_std": float(np.mean(pred_sc.uncertainty.resolved_std())) if pred_sc.uncertainty else 0.0,
        }

    def audit_validation_splits(self) -> Dict[str, float]:
        """Read-only post-hoc diagnostic returning both `val_screen` and `val_confirm` splits
        for auditing (NEVER passed to advisers)."""
        return self._evaluate_mdl_splits(
            self.active_features, self.weights_, self.bias_, self.resid_std_, self.cov_inv_
        )

    def formulate_questions(self, X_pool: Optional[Any] = None) -> List[Question]:
        """Formulate specific diagnostic-backed questions based on residuals, uncertainty,
        competing explanations, catastrophic errors, discovery barriers, and optional pool EIG.

        Strictly permutation-equivariant across all `d` features (no hardcoded index cutoffs)
        and strictly isolated from `val_confirm` and test data!
        """
        X_sc = self.X_val[self._val_screen_idx]
        y_sc = self.y_val[self._val_screen_idx]
        pred_sc = self.predict(X_sc)
        r_sc = y_sc - pred_sc.mean
        err_sc = np.abs(r_sc)
        cat_rate = float(np.mean(err_sc > self.cat_threshold))
        r_std = float(np.std(r_sc))
        y_std = float(np.std(y_sc)) + 1e-8
        unexplained_frac = float((r_std ** 2) / max(y_std ** 2, 1e-8))

        # Strictly permutation-equivariant residual pair & 3-way parity screens on X_train!
        r_tr = self.y_train - self.predict(self.X_train).mean
        p_floor_q = float(self.strategy.get("pair_corr_floor", 0.16))
        top_pairs, top_triples = self._screen_interactions_equivariant(
            r_tr,
            include_pairs=True,
            include_triples=(unexplained_frac > 0.12 and self.n_features >= 3),
            include_hinge_pairs=bool(self.strategy.get("enable_hinge_pairs", False)),
            max_pairs=6,
            max_triples=3,
            pair_corr_floor=p_floor_q,
            triple_corr_floor=0.22,
        )

        questions: List[Question] = []
        q_prefix = f"q_r{self.round_idx}"

        # Q1: Residual structure / correlated-difference / interaction barrier
        if unexplained_frac > 0.08 or top_pairs or top_triples or self._correlated_pairs_cache:
            questions.append(
                Question(
                    question_id=f"{q_prefix}_resid",
                    round_idx=self.round_idx,
                    kind="residual_structure",
                    summary=(
                        f"Unexplained screening variance is {100.0 * unexplained_frac:.1f}% "
                        f"(RMSE={math.sqrt(float(np.mean(r_sc**2))):.3f}); "
                        f"found {len(self._correlated_pairs_cache)} correlated pairs, "
                        f"{len(top_pairs)} residual pairs, {len(top_triples)} 3-way parity candidates."
                    ),
                    diagnostics={
                        "unexplained_var_frac": round(unexplained_frac, 4),
                        "top_residual_pairs": top_pairs,
                        "top_residual_triples": top_triples,
                        "correlated_pairs": list(self._correlated_pairs_cache),
                    },
                    allowed_categories=("propose_knowledge", "invent_representation", "adjust_strategy"),
                )
            )

        # Q2: Catastrophic errors
        if cat_rate > 0.05:
            worst_idx = np.argsort(err_sc)[::-1][:5].tolist()
            questions.append(
                Question(
                    question_id=f"{q_prefix}_cat",
                    round_idx=self.round_idx,
                    kind="catastrophic_error",
                    summary=f"Catastrophic error rate (|e|>{self.cat_threshold}) is {100.0 * cat_rate:.1f}% on val_screen.",
                    diagnostics={
                        "cat_rate": round(cat_rate, 4),
                        "q99_err": round(float(np.quantile(err_sc, 0.99)), 4),
                        "worst_screen_indices": [int(i) for i in worst_idx],
                    },
                    allowed_categories=("invent_representation", "propose_knowledge", "adjust_strategy"),
                )
            )

        # Q3: Suspected discovery barrier (stall)
        if self.stall_streak >= 1:
            questions.append(
                Question(
                    question_id=f"{q_prefix}_stall",
                    round_idx=self.round_idx,
                    kind="discovery_barrier",
                    summary=f"Search stalled for {self.stall_streak} consecutive round(s) at interaction_order={self.strategy['interaction_order']}, warp={self.strategy['warp']}.",
                    diagnostics={
                        "stall_streak": self.stall_streak,
                        "strategy": dict(self.strategy),
                        "top_residual_pairs": top_pairs,
                        "top_residual_triples": top_triples,
                    },
                    allowed_categories=("adjust_strategy", "invent_representation", "propose_knowledge", "pause_or_rollback"),
                )
            )

        # Q4: Informative next observation suggestions from unlabeled pool (uncertainty / EIG)
        if X_pool is not None:
            Xp = np.atleast_2d(np.asarray(X_pool, dtype=np.float64))
            if len(Xp) > 0:
                p_pool = self.predict(Xp)
                stds = p_pool.uncertainty.resolved_std() if p_pool.uncertainty else np.ones(len(Xp))
                eig_bits = 0.5 * np.log2(1.0 + (stds ** 2) / max(self.resid_std_ ** 2, 1e-8))
                top_q = np.argsort(eig_bits)[::-1][: min(5, len(Xp))].copy().tolist()
                questions.append(
                    Question(
                        question_id=f"{q_prefix}_obs",
                        round_idx=self.round_idx,
                        kind="informative_observation",
                        summary=f"Identified top {len(top_q)} highest-uncertainty / EIG pool observations (max EIG={float(eig_bits[top_q[0]]):.3f} bits).",
                        diagnostics={
                            "top_pool_indices": [int(i) for i in top_q],
                            "top_pool_eig_bits": [round(float(eig_bits[i]), 4) for i in top_q],
                        },
                        allowed_categories=("request_evidence",),
                        suggested_observations=[int(i) for i in top_q],
                    )
                )

        return questions

    # ------------------------------------------------------------------
    # Autonomous Candidate Generation (Strictly Permutation-Equivariant!)
    # ------------------------------------------------------------------
    def warm_start_physical_basis(
        self,
        *,
        alpha_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
        max_basis_features: Optional[int] = None,
        block_struct_bits: float = 0.5,
        min_confirm_gain_bits: float = 0.0,
    ) -> Dict[str, Any]:
        """Block-admit a cross-validated ridge physical basis before greedy symbolic discovery.

        Fixes cold-start starvation on dense correlated physical representations (where greedy
        1-term-per-round additions stall far below a full physical ridge baseline) while staying
        strictly permutation-equivariant and GIGO-safe:
          1. Ranks non-degenerate input columns on `X_train` via standardized ridge + marginal signal
             (zero column-index bias).
          2. Screens nested block sizes `k in {1, 2, 4, 8, ... , d}` x `alpha_grid` strictly on
             `val_screen` (never peeking at `val_confirm`!).
          3. Gates the single best screen block on untouched `val_confirm` via anytime Kraft MDL
             (counting every screened `(k, alpha)` grid point in `cumulative_candidates_tested`),
             so pure-noise / distractor matrices admit 0 features while genuine physical bases
             warm-start cleanly for subsequent nonlinear symbolic residual discovery.
        """
        existing_ids = {sp.feature_id for sp in self.active_features}
        n_tr, d = self.X_train.shape
        if n_tr < 4 or d == 0:
            return {"admitted": False, "n_features": 0, "reason": "insufficient_data"}

        # Identify non-degenerate candidate linear coordinates not yet active
        mu_tr = np.mean(self.X_train, axis=0)
        sd_tr = np.std(self.X_train, axis=0)
        valid_cols = [
            j for j in range(d)
            if sd_tr[j] > 1e-8 and f"linear_{j}" not in existing_ids
        ]
        if not valid_cols:
            return {"admitted": False, "n_features": 0, "reason": "no_unused_linear_columns"}

        # Strictly permutation-equivariant ranking on X_train residuals (current model residual)
        r_tr = self.y_train - self.predict(self.X_train).mean
        Z_tr = (self.X_train[:, valid_cols] - mu_tr[valid_cols]) / sd_tr[valid_cols]
        r_c = r_tr - float(np.mean(r_tr))
        m_v = len(valid_cols)
        # Standardized ridge importance + marginal correlation (order-invariant across columns)
        lam_rank = max(1.0, 0.05 * float(n_tr))
        try:
            w_rank = np.linalg.solve(
                Z_tr.T @ Z_tr + lam_rank * np.eye(m_v, dtype=np.float64),
                Z_tr.T @ r_c,
            )
        except np.linalg.LinAlgError:
            w_rank = (Z_tr.T @ r_c) / max(float(n_tr), 1.0)
        marg = np.abs((Z_tr.T @ r_c) / max(float(n_tr), 1.0))
        w_abs = np.abs(w_rank)
        score = (w_abs / max(float(np.max(w_abs)), 1e-12)) + 0.5 * (marg / max(float(np.max(marg)), 1e-12))
        order = np.argsort(score, kind="mergesort")[::-1]
        ranked_cols = [valid_cols[int(idx)] for idx in order]

        cap = m_v if max_basis_features is None else max(1, min(int(max_basis_features), m_v))
        k_set = {cap}
        k_cur = 1
        while k_cur < cap:
            k_set.add(k_cur)
            k_cur *= 2
        k_grid = sorted(k_set)
        alphas = [float(a) for a in alpha_grid if float(a) > 0.0] or [1e-2, 1.0, 10.0]

        base_splits = self._evaluate_mdl_splits(
            self.active_features, self.weights_, self.bias_, self.resid_std_, self.cov_inv_
        )
        best_sc_mdl = float(base_splits["val_screen_mdl_bits"])
        best_cand: Optional[Tuple[List[FeatureSpec], float, np.ndarray, float, float, np.ndarray, Dict[str, float]]] = None
        n_tested = 0

        for k in k_grid:
            cols_k = sorted(ranked_cols[:k])
            new_specs = [
                make_feature_spec(
                    "linear",
                    [c],
                    origin="warm_start_ridge_basis",
                    struct_bits=float(block_struct_bits),
                )
                for c in cols_k
            ]
            cand_feats = list(self.active_features) + new_specs
            for lam in alphas:
                n_tested += 1
                try:
                    w_c, b_c, rstd_c, cinv_c = self._fit_ridge(cand_feats, ridge_alpha=lam)
                except np.linalg.LinAlgError:
                    continue
                sp_c = self._evaluate_mdl_splits(cand_feats, w_c, b_c, rstd_c, cinv_c)
                if sp_c["val_screen_mdl_bits"] < best_sc_mdl - 1e-6:
                    best_sc_mdl = float(sp_c["val_screen_mdl_bits"])
                    best_cand = (new_specs, lam, w_c, b_c, rstd_c, cinv_c, sp_c)

        self.cumulative_candidates_tested += max(1, n_tested)
        self._kraft_eval_step += 1

        if best_cand is None:
            return {
                "admitted": False,
                "n_features": 0,
                "n_tested": n_tested,
                "reason": "no_screen_improvement",
            }

        new_specs, best_lam, w_c, b_c, rstd_c, cinv_c, sp_c = best_cand
        sel_bits = float(kraft_selection_bits(max(1, n_tested), self._kraft_eval_step, alpha=self.kraft_alpha))
        raw_cf_gain = float(base_splits["val_confirm_mdl_bits"]) - float(sp_c["val_confirm_mdl_bits"])
        net_cf_gain = raw_cf_gain - sel_bits

        if net_cf_gain <= float(min_confirm_gain_bits):
            return {
                "admitted": False,
                "n_features": 0,
                "n_tested": n_tested,
                "candidate_k": len(new_specs),
                "candidate_alpha": best_lam,
                "net_confirm_gain_bits": round(net_cf_gain, 4),
                "reason": "kraft_confirm_rejected",
            }

        self.active_features.extend(new_specs)
        self.strategy["ridge_alpha"] = float(best_lam)
        self.weights_ = w_c
        self.bias_ = b_c
        self.resid_std_ = rstd_c
        self.cov_inv_ = cinv_c
        return {
            "admitted": True,
            "n_features": len(new_specs),
            "n_tested": n_tested,
            "ridge_alpha": float(best_lam),
            "net_confirm_gain_bits": round(net_cf_gain, 4),
            "val_screen_rmse": round(float(sp_c["val_screen_rmse"]), 6),
            "val_confirm_rmse": round(float(sp_c["val_confirm_rmse"]), 6),
        }


    def _screen_univariate_nonlinear_equivariant(
        self,
        r_tr: np.ndarray,
        *,
        seen_ids: set,
        univar_corr_floor: float = 0.08,
        max_per_kind: int = 6,
    ) -> List[Tuple[float, FeatureSpec]]:
        """Strictly permutation-equivariant univariate nonlinear screen across ALL `d` columns:
          - `square(x_j)` = `x_j^2` (even-symmetry & quadratic discovery, independent of linear corr!)
          - `abs(x_j)`    = `|x_j|` (asymptotic piecewise-linear symmetry, skipped on constant-sign cols)
          - `hinge_pos(x_j, knot)` = `max(0, x_j - knot)` over strictly train-only quantile knots (+ 0.0)
        Uses MARS linear-first hierarchy and exact partial-correlation orthogonalization against active
        linear columns so knot ranking reflects true 2-term slope-break gain without tail-knot norm bias.
        """
        n_full, d = self.X_train.shape
        if n_full < 10 or d == 0:
            return []
        if n_full > 20_000:
            scr_idx = np.linspace(0, n_full - 1, 20_000, dtype=np.int64)
            X_scr = self.X_train[scr_idx]
            r_scr = r_tr[scr_idx]
        else:
            X_scr = self.X_train
            r_scr = r_tr

        n = len(X_scr)
        r_c = r_scr - float(np.mean(r_scr))
        r_norm = float(np.linalg.norm(r_c)) + 1e-8
        r_unit = r_c / r_norm

        active_lin_cols = {
            sp.indices[0] for sp in self.active_features if sp.kind == "linear" and len(sp.indices) == 1
        }
        X_c = X_scr - np.mean(X_scr, axis=0, keepdims=True)
        x_norms = np.linalg.norm(X_c, axis=0)
        X_unit = np.divide(X_c, np.maximum(x_norms, 1e-8)[None, :])

        hits: List[Tuple[float, FeatureSpec]] = []

        # 1. Univariate `square` across all d columns (skipped inside target_chart='log' per BUG-005!)
        if self.target_chart != "log":
            Sq = X_scr ** 2
            Sqc = Sq - np.mean(Sq, axis=0, keepdims=True)
            if active_lin_cols:
                for j_act in active_lin_cols:
                    if x_norms[j_act] > 1e-8:
                        Sqc[:, j_act] = Sqc[:, j_act] - X_unit[:, j_act] * float(np.dot(X_unit[:, j_act], Sqc[:, j_act]))
            sq_norm = np.linalg.norm(Sqc, axis=0)
            valid_sq = sq_norm > 1e-8
            corrs_sq = np.zeros(d, dtype=np.float64)
            corrs_sq[valid_sq] = np.abs((r_unit @ Sqc[:, valid_sq]) / sq_norm[valid_sq])
            sq_idx = np.flatnonzero(corrs_sq >= univar_corr_floor)
            if len(sq_idx) > 0:
                sq_order = sq_idx[np.argsort(corrs_sq[sq_idx])[::-1]]
                added_sq = 0
                for j in sq_order:
                    sp = make_feature_spec("square", [int(j)], origin="autonomous")
                    if sp.feature_id in seen_ids or sp.feature_id in self._rejected_ids:
                        continue
                    hits.append((round(float(corrs_sq[j]), 6), sp))
                    added_sq += 1
                    if added_sq >= max_per_kind:
                        break

        # 2. Univariate `abs` across all sign-crossing columns (skip constant-sign cols where |x| == +-x)
        col_min = np.min(X_scr, axis=0)
        col_max = np.max(X_scr, axis=0)
        sign_crossing = (col_min < -1e-8) & (col_max > 1e-8)
        if np.any(sign_crossing):
            Ab = np.abs(X_scr)
            Abc = Ab - np.mean(Ab, axis=0, keepdims=True)
            if active_lin_cols:
                for j_act in active_lin_cols:
                    if sign_crossing[j_act] and x_norms[j_act] > 1e-8:
                        Abc[:, j_act] = Abc[:, j_act] - X_unit[:, j_act] * float(np.dot(X_unit[:, j_act], Abc[:, j_act]))
            ab_norm = np.linalg.norm(Abc, axis=0)
            valid_ab = sign_crossing & (ab_norm > 1e-8)
            corrs_ab = np.zeros(d, dtype=np.float64)
            corrs_ab[valid_ab] = np.abs((r_unit @ Abc[:, valid_ab]) / ab_norm[valid_ab])
            ab_idx = np.flatnonzero(corrs_ab >= univar_corr_floor)
            if len(ab_idx) > 0:
                ab_order = ab_idx[np.argsort(corrs_ab[ab_idx])[::-1]]
                added_ab = 0
                for j in ab_order:
                    sp = make_feature_spec("abs", [int(j)], origin="autonomous")
                    if sp.feature_id in seen_ids or sp.feature_id in self._rejected_ids:
                        continue
                    hits.append((round(float(corrs_ab[j]), 6), sp))
                    added_ab += 1
                    if added_ab >= max_per_kind:
                        break

        # 3. Univariate continuous 1D `hinge_pos(x_j, t)` = max(0, x_j - t) over train-only quantile knots
        q_grid = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
        min_side = max(5, int(round(0.03 * n)))
        hinge_hits: List[Tuple[float, FeatureSpec]] = []
        for j in range(d):
            col_j = X_scr[:, j]
            if float(col_max[j] - col_min[j]) <= 1e-8:
                continue
            if j not in active_lin_cols and self.stall_streak == 0:
                lin_corr_j = abs(float(np.dot(X_unit[:, j], r_unit))) if x_norms[j] > 1e-8 else 0.0
                if lin_corr_j >= 0.25:
                    continue
            qs = np.quantile(col_j, q_grid)
            knot_vals = [round(float(kv), 4) for kv in qs]
            if float(qs[0]) < 0.0 < float(qs[-1]):
                knot_vals.append(0.0)
            uniq_knots = sorted(set(knot_vals))
            if not uniq_knots:
                continue
            K_arr = np.asarray(uniq_knots, dtype=np.float64)
            H_mat = np.maximum(0.0, col_j[:, None] - K_arr[None, :])
            n_pos = np.sum(H_mat > 0.0, axis=0)
            valid_k = (n_pos >= min_side) & ((n - n_pos) >= min_side)
            if not np.any(valid_k):
                continue
            Hc = H_mat - np.mean(H_mat, axis=0, keepdims=True)
            if j in active_lin_cols and x_norms[j] > 1e-8:
                xj_u = X_unit[:, j]
                Hc = Hc - xj_u[:, None] * (xj_u @ Hc)[None, :]
            h_norm = np.linalg.norm(Hc, axis=0)
            valid_k = valid_k & (h_norm > 1e-8)
            if not np.any(valid_k):
                continue
            corrs_h = np.zeros(len(uniq_knots), dtype=np.float64)
            corrs_h[valid_k] = np.abs((r_unit @ Hc[:, valid_k]) / h_norm[valid_k])
            k_ord = np.argsort(corrs_h)[::-1]
            for ki in k_ord:
                c_val = float(corrs_h[ki])
                if c_val < univar_corr_floor:
                    break
                sp = make_feature_spec("hinge_pos", [j], params={"knot": float(uniq_knots[ki])}, origin="autonomous")
                if sp.feature_id in seen_ids or sp.feature_id in self._rejected_ids:
                    continue
                hinge_hits.append((round(c_val, 6), sp))
                break  # best untested knot per column
        hinge_hits.sort(key=lambda t: t[0], reverse=True)
        hits.extend(hinge_hits[:max_per_kind])


        # 4. Opt-in Log Lens (`log_pos`, `inv_pos`) and Periodic (`sin`, `cos`) univariate primitives
        want_log_uni = self._rich_flag_active("enable_log_lens") or (self.target_chart == "log")
        want_per_uni = self._rich_flag_active("enable_periodic") and (self.target_chart != "log")
        if want_log_uni or want_per_uni:
            rich_hits: List[Tuple[float, FeatureSpec]] = []
            for j in range(d):
                xj = X_scr[:, j]
                if float(col_max[j] - col_min[j]) <= 1e-8 or not self._train_is_continuous[j]:
                    continue
                r_ops: List[Tuple[str, np.ndarray, Optional[Dict[str, Any]]]] = []
                if want_log_uni and self._train_pos_floors[j] is not None:
                    fl_j = self._train_pos_floors[j]
                    r_ops.append(("log_pos", np.log(np.maximum(xj, fl_j)), {"floor": fl_j}))
                    if self.target_chart != "log":
                        r_ops.append(("inv_pos", 1.0 / np.maximum(xj, fl_j), {"floor": fl_j}))
                if want_per_uni:
                    r_ops.append(("sin", np.sin(xj), None))
                    r_ops.append(("cos", np.cos(xj), None))
                for kind_u, vec_u, p_u in r_ops:
                    vc = vec_u - float(np.mean(vec_u))
                    vn = float(np.linalg.norm(vc))
                    if vn > 1e-8:
                        sc_u = abs(float(np.dot(vc, r_unit) / vn))
                        if sc_u >= univar_corr_floor:
                            sb_u = 4.0 if (kind_u == "log_pos" and self.target_chart == "log") else None
                            sp = make_feature_spec(kind_u, [j], params=p_u, origin="autonomous", struct_bits=sb_u)
                            if sp.feature_id not in seen_ids and sp.feature_id not in self._rejected_ids:
                                rich_hits.append((round(sc_u, 6), sp))
            rich_hits.sort(key=lambda t: t[0], reverse=True)
            hits.extend(rich_hits[: max_per_kind * 2])

        hits.sort(key=lambda t: (t[0], t[1].kind), reverse=True)
        return hits

    def _generate_autonomous_candidates(self) -> List[FeatureSpec]:
        active_ids = {sp.feature_id for sp in self.active_features}
        cands: List[FeatureSpec] = []
        seen = set(active_ids)
        order = int(self.strategy.get("interaction_order", 1))
        warp = int(self.strategy.get("warp", 0))
        max_c = int(self.strategy.get("max_candidates", 24))

        def _add(sp: FeatureSpec) -> None:
            if sp.feature_id not in seen and sp.feature_id not in self._rejected_ids:
                cands.append(sp)
                seen.add(sp.feature_id)

        # 1. User/adviser-registered EKI candidates first
        for sp in self.eki_candidates:
            _add(sp)

        # 2. Rank ALL linear features by exact correlation with X_train working residual
        r_tr = self._working_residual_train()
        if self.strategy.get("robust_loss") in ("student_t", "huber") and (not self._is_binary_target):
            med_r = float(np.median(r_tr))
            mad_r = max(1.4826 * float(np.median(np.abs(r_tr - med_r))), 1e-6)
            r_tr = np.clip(r_tr - med_r, -4.0 * mad_r, 4.0 * mad_r)
        r_c = r_tr - np.mean(r_tr)
        r_n = float(np.linalg.norm(r_c)) + 1e-8
        X_c = self.X_train - np.mean(self.X_train, axis=0, keepdims=True)
        X_norms = np.linalg.norm(X_c, axis=0) + 1e-8
        corrs_vec = np.abs((X_c.T @ r_c) / (X_norms * r_n))
        lin_scores = [(round(float(corrs_vec[j]), 6), j) for j in range(self.n_features)]
        lin_scores.sort(key=lambda t: t[0], reverse=True)
        p_floor_a = float(self.strategy.get("pair_corr_floor", 0.10))
        uni_floor = float(self.strategy.get("univariate_nl_corr_floor", min(0.08, p_floor_a)))
        # Equal 4-bit footing for `linear` (exact exponential exp(a*x)) and `log_pos` (exact power law x^a)
        # inside target_chart='log' (BUG-008 fix). For wide tables (`d > 24`, BUG-013 fix), apply
        # greedy correlation non-maximum suppression (|corr| < 0.70) so correlated spectral/genomic
        # neighbors never monopolize all candidate slots and crowd out secondary independent peaks!
        rej_lin_vecs: List[np.ndarray] = []
        if self.n_features > 24:
            for fid_r in self._rejected_ids:
                if fid_r.startswith("linear_"):
                    try:
                        rj = int(fid_r.split("_", 1)[1])
                        if 0 <= rj < self.n_features:
                            rej_lin_vecs.append(X_c[:, rj] / X_norms[rj])
                    except ValueError:
                        pass
            picked_lin: List[Tuple[float, int]] = []
            picked_vecs: List[np.ndarray] = []
            skipped_lin: List[Tuple[float, int]] = []
            for sc_l, j in lin_scores:
                fid_j = f"linear_{j}"
                if fid_j in seen or fid_j in self._rejected_ids:
                    continue
                vj = X_c[:, j] / X_norms[j]
                if (
                    all(abs(float(np.dot(vj, vk))) < 0.70 for vk in picked_vecs)
                    and all(abs(float(np.dot(vj, vr))) < 0.70 for vr in rej_lin_vecs)
                ):
                    picked_lin.append((sc_l, j))
                    picked_vecs.append(vj)
                else:
                    skipped_lin.append((sc_l, j))
            lin_scores = picked_lin + skipped_lin

        # 2b. Univariate nonlinear screen: `square`, `abs`, continuous `hinge_pos`, plus
        #     optional `log_pos`/`inv_pos` (Log Lens) and `sin`/`cos` (Periodic) when enabled!
        active_linear_cols = {
            sp.indices[0] for sp in self.active_features if sp.kind == "linear" and len(sp.indices) == 1
        }
        want_log_uni = self._rich_flag_active("enable_log_lens") or (self.target_chart == "log")
        want_per_uni = self._rich_flag_active("enable_periodic") and (self.target_chart != "log")
        univar_hits: List[Tuple[float, FeatureSpec]] = []
        for j in range(self.n_features):
            xj = self.X_train[:, j]
            if float(np.std(xj)) <= 1e-8:
                continue
            uni_ops: List[Tuple[str, np.ndarray, Optional[Dict[str, Any]]]] = []
            if float(np.min(xj)) < 0.0:
                uni_ops.append(("abs", np.abs(xj), None))
            if self.target_chart != "log":
                uni_ops.insert(0, ("square", xj ** 2, None))
            if want_log_uni and self._train_pos_floors[j] is not None and self._train_is_continuous[j]:
                fl_j = self._train_pos_floors[j]
                uni_ops.append(("log_pos", np.log(np.maximum(xj, fl_j)), {"floor": fl_j}))
                if self.target_chart != "log":
                    uni_ops.append(("inv_pos", 1.0 / np.maximum(xj, fl_j), {"floor": fl_j}))
            if want_per_uni and self._train_is_continuous[j]:
                uni_ops.append(("sin", np.sin(xj), None))
                uni_ops.append(("cos", np.cos(xj), None))
            for kind_u, vec_u, p_u in uni_ops:
                vc = vec_u - float(np.mean(vec_u))
                vn = float(np.linalg.norm(vc))
                if vn > 1e-8:
                    sc_u = abs(float(np.dot(vc, r_c) / (vn * r_n)))
                    if sc_u >= uni_floor:
                        if rej_lin_vecs and any(abs(float(np.dot(vc / vn, vr))) >= 0.70 for vr in rej_lin_vecs):
                            continue
                        sb_u = 4.0 if (kind_u == "log_pos" and self.target_chart == "log") else None
                        sp_u = make_feature_spec(kind_u, [j], params=p_u, origin="autonomous", struct_bits=sb_u)
                        if sp_u.feature_id not in seen and sp_u.feature_id not in self._rejected_ids:
                            univar_hits.append((round(sc_u, 6), sp_u))
            if j in active_linear_cols:
                for knot in self._train_hinge_knots[j]:
                    hv = np.maximum(0.0, xj - knot)
                    hc = hv - float(np.mean(hv))
                    hn = float(np.linalg.norm(hc))
                    if hn > 1e-8:
                        sc_h = abs(float(np.dot(hc, r_c) / (hn * r_n)))
                        if sc_h >= uni_floor:
                            sp_h = make_feature_spec("hinge_pos", [j], params={"knot": knot}, origin="autonomous")
                            if sp_h.feature_id not in seen and sp_h.feature_id not in self._rejected_ids:
                                univar_hits.append((round(sc_h, 6), sp_h))
        univar_hits.sort(key=lambda t: (t[0], t[1].feature_id), reverse=True)

        # 2c. 1-Step Declarative Composition over ALREADY-ACCEPTED features (bounded depth <= 2!)
        comp_cands: List[FeatureSpec] = []
        if self._rich_flag_active("enable_composition") and self.active_features:
            comp_cands = self._screen_active_compositions(r_c, r_n, corr_floor=uni_floor)

        # 2d. Opt-In Odd / Visionary Primitives (`lorentzian`, `frac_sawtooth`, `hyperbolic_sqrt`,
        #     `oblique_cancel`, `xor4`) when explicitly toggled via `enable_odd_primitives`!
        if self._odd_primitives_active():
            odd_cands = self._screen_odd_primitives(r_c, r_n)
            for sp_o in odd_cands[: max(6, max_c // 3)]:
                _add(sp_o)

        # 3 & 4. Permutation-equivariant pairwise & 3-way (zero-marginal!) screens across ALL d columns!
        #        Auto-escalate to pairwise screening on stall when no external adviser is attached.
        want_pairs = (order >= 2 or warp >= 2 or (self.adviser is None and self.stall_streak >= 1))
        want_triples = (order >= 3 or warp >= 6)
        eq_pairs: List[Dict[str, Any]] = []
        eq_triples: List[Dict[str, Any]] = []
        if want_pairs or want_triples:
            eq_pairs, eq_triples = self._screen_interactions_equivariant(
                r_tr,
                include_pairs=want_pairs,
                include_triples=want_triples,
                include_hinge_pairs=bool(self.strategy.get("enable_hinge_pairs", False)),
                max_pairs=max(8, max_c // 2),
                max_triples=4,
                pair_corr_floor=p_floor_a,
                triple_corr_floor=0.16,
            )

        # Equal 4-bit footing for `linear` and `log_pos` inside target_chart='log' (BUG-008 fix).
        lin_sb = 4.0
        has_pairs = bool(eq_pairs or eq_triples)
        has_univar = bool(univar_hits or comp_cands)
        if has_pairs and has_univar:
            n_lin_budget = min(self.n_features, max(4, max_c // 3))
            n_uni_budget = max(6, max_c // 3)
        elif has_pairs:
            n_lin_budget = min(self.n_features, max(4, max_c // 2))
            n_uni_budget = 0
        elif has_univar:
            n_lin_budget = min(self.n_features, max(4, max_c // 2))
            n_uni_budget = max(6, max_c // 2)
        else:
            n_lin_budget = min(self.n_features, max_c)
            n_uni_budget = 0

        for _sc, j in lin_scores[:n_lin_budget]:
            _add(make_feature_spec("linear", [j], origin="autonomous", struct_bits=lin_sb))
        for _sc, sp in univar_hits[:n_uni_budget]:
            _add(sp)
        for sp_c in comp_cands[: max(6, max_c // 3)]:
            _add(sp_c)
        for item in eq_pairs:
            p_item = {"floor": item["floor"]} if "floor" in item else None
            _add(make_feature_spec(str(item["kind"]), [item["i"], item["j"]], params=p_item, origin="autonomous"))
        for item in eq_triples:
            _add(make_feature_spec("xor3", [item["i"], item["j"], item["k"]], origin="autonomous"))

        # Top up any unused capacity with leftover ranked linear & univariate candidates
        if len(cands) < max_c:
            for _sc, j in lin_scores[n_lin_budget:]:
                if len(cands) >= max_c:
                    break
                _add(make_feature_spec("linear", [j], origin="autonomous", struct_bits=lin_sb))
            for _sc, sp in univar_hits[n_uni_budget:]:
                if len(cands) >= max_c:
                    break
                _add(sp)

        return cands[:max_c]

    def _feature_unit_label(self, sp: FeatureSpec) -> Optional[str]:
        """Infer a homogeneous physical unit label for `sp` when `self.feature_units` is declared."""
        if self.feature_units is None or not sp.indices:
            return None
        if sp.kind in ("linear", "abs", "hinge_pos", "abs_diff", "corr_diff", "corr_sum"):
            units = {self.feature_units[i] for i in sp.indices}
            if len(units) == 1:
                u = next(iter(units))
                return u
            return None
        if sp.kind in ("square", "sq_diff"):
            units = {self.feature_units[i] for i in sp.indices}
            if len(units) == 1:
                u = next(iter(units))
                return None if u is None else f"({u})^2"
            return None
        if sp.kind == "compose":
            op = str(sp.params.get("op", ""))
            chs = [FeatureSpec.from_dict(c) for c in sp.params.get("children", [])]
            if op in ("max", "min", "l2_norm") and len(chs) == 2:
                u0, u1 = self._feature_unit_label(chs[0]), self._feature_unit_label(chs[1])
                return u0 if (u0 is not None and u0 == u1) else None
            if op == "sum_sq" and len(chs) == 2:
                u0, u1 = self._feature_unit_label(chs[0]), self._feature_unit_label(chs[1])
                return f"({u0})^2" if (u0 is not None and u0 == u1) else None
        return None

    def _screen_active_compositions(
        self,
        r_c: np.ndarray,
        r_n: float,
        *,
        corr_floor: float = 0.08,
    ) -> List[FeatureSpec]:
        """Propose 1-step declarative compositions strictly over already-accepted features (depth <= 2)."""
        eligible = [sp for sp in self.active_features if _feature_depth(sp) <= 1][:10]
        if not eligible:
            return []
        vals_tr: List[np.ndarray] = []
        for sp in eligible:
            sc = self._compute_train_scale(sp)
            vals_tr.append(eval_feature_spec(sp, self.X_train, train_stats={"scale": sc}))
        want_per = self._rich_flag_active("enable_periodic") and (self.target_chart != "log")
        scored: List[Tuple[float, FeatureSpec]] = []

        def _score_vec(vec: np.ndarray) -> float:
            if not np.all(np.isfinite(vec)):
                return 0.0
            vc = vec - float(np.mean(vec))
            vn = float(np.linalg.norm(vc))
            if vn <= 1e-8:
                return 0.0
            return abs(float(np.dot(vc, r_c) / (vn * r_n)))

        # 1. Unary compositions on already-accepted nonlinear/compound features
        in_log_chart = (self.target_chart == "log")
        _POS_SAFE_DENOM_KINDS = ("abs", "abs_diff", "square", "sq_diff")

        def _is_safe_pos_denom(sp_d: FeatureSpec, vd: np.ndarray) -> Optional[float]:
            mn_d = float(np.min(vd))
            sd_d = float(np.std(vd))
            if mn_d <= 0.0 or mn_d <= 0.1 * sd_d:
                return None
            # Only allow denominators that are structurally non-negative (or positive continuous linear/compose)
            if sp_d.kind in _POS_SAFE_DENOM_KINDS:
                return max(1e-12, 0.5 * mn_d)
            if sp_d.kind == "linear" and self._train_is_continuous[sp_d.indices[0]]:
                return max(1e-12, 0.5 * mn_d)
            if sp_d.kind == "compose" and sp_d.params.get("op") in ("sum_sq", "l2_norm", "sqrt_pos", "square"):
                return max(1e-12, 0.5 * mn_d)
            return None

        for idx_a, sp_a in enumerate(eligible):
            va = vals_tr[idx_a]
            mn_a = float(np.min(va))
            u_ops: List[Tuple[str, np.ndarray, Optional[float]]] = []
            fl_safe = _is_safe_pos_denom(sp_a, va)
            if fl_safe is not None and sp_a.kind not in ("linear", "log_pos"):
                u_ops.append(("log_pos", np.log(np.maximum(va, fl_safe)), fl_safe))
                if not in_log_chart and sp_a.kind != "inv_pos":
                    u_ops.append(("inv_pos", 1.0 / np.maximum(va, fl_safe), fl_safe))
            if mn_a >= 0.0 and sp_a.kind not in ("linear", "abs", "abs_diff"):
                u_ops.append(("sqrt_pos", np.sqrt(np.maximum(va, 0.0)), None))
            if not in_log_chart and sp_a.kind not in ("linear", "square", "sq_diff"):
                u_ops.append(("square", va ** 2, None))
            if want_per and sp_a.kind not in ("linear", "sin", "cos", "cos_diff", "sin_diff", "cos_prod", "sin_prod"):
                u_ops.append(("cos", np.cos(va), None))
                u_ops.append(("sin", np.sin(va), None))
            for op_name, v_cand, fl_opt in u_ops:
                sc = _score_vec(v_cand)
                if sc >= corr_floor:
                    pr: Dict[str, Any] = {"op": op_name, "children": [sp_a.to_dict()]}
                    if fl_opt is not None:
                        pr["floor"] = fl_opt
                    sp_new = make_feature_spec("compose", sp_a.indices, params=pr, origin="autonomous")
                    scored.append((round(sc, 6), sp_new))

        # 2b. Zero-marginal modulation: `active_f * linear(j)` (only in raw chart, avoiding exp(x*y) blow-up!)
        if not in_log_chart and self.n_features <= 64:
            X_tr_c = self.X_train
            for idx_a, sp_a in enumerate(eligible):
                if sp_a.kind == "linear":
                    continue  # linear * linear is already covered by pair_prod
                va = vals_tr[idx_a]
                P_mod = va[:, None] * X_tr_c  # (n, d)
                Pc = P_mod - np.mean(P_mod, axis=0, keepdims=True)
                pn = np.linalg.norm(Pc, axis=0)
                valid = pn > 1e-8
                if not np.any(valid):
                    continue
                corrs = np.zeros(self.n_features, dtype=np.float64)
                corrs[valid] = np.abs((r_c @ Pc[:, valid]) / (pn[valid] * r_n))
                hits = np.flatnonzero(corrs >= corr_floor)
                for j in hits:
                    j_i = int(j)
                    if j_i in sp_a.indices and sp_a.kind in ("square", "abs"):
                        continue
                    sp_lin = make_feature_spec("linear", [j_i], origin="autonomous")
                    pr = {"op": "prod", "children": [sp_a.to_dict(), sp_lin.to_dict()]}
                    leaf_idx = sorted(set(sp_a.indices) | {j_i})
                    sp_new = make_feature_spec("compose", leaf_idx, params=pr, origin="autonomous")
                    scored.append((round(float(corrs[j_i]), 6), sp_new))

        # 2. Binary compositions on pairs of already-accepted features
        m_e = len(eligible)
        for a in range(m_e):
            sp_a, va = eligible[a], vals_tr[a]
            ua = self._feature_unit_label(sp_a)
            for b in range(a + 1, m_e):
                sp_b, vb = eligible[b], vals_tr[b]
                ub = self._feature_unit_label(sp_b)
                same_unit_ok = (self.feature_units is None) or (ua is not None and ub is not None and ua == ub)
                b_ops: List[Tuple[str, np.ndarray, Optional[float], List[Dict[str, Any]]]] = []
                if not in_log_chart:
                    b_ops.append(("prod", va * vb, None, [sp_a.to_dict(), sp_b.to_dict()]))
                    # Ordered ratios a/b and b/a ONLY for structurally positive, pole-safe denominators!
                    fl_b = _is_safe_pos_denom(sp_b, vb)
                    if fl_b is not None:
                        b_ops.append(("ratio_pos", va / np.maximum(vb, fl_b), fl_b, [sp_a.to_dict(), sp_b.to_dict()]))
                    fl_a = _is_safe_pos_denom(sp_a, va)
                    if fl_a is not None:
                        b_ops.append(("ratio_pos", vb / np.maximum(va, fl_a), fl_a, [sp_b.to_dict(), sp_a.to_dict()]))
                if same_unit_ok:
                    s2 = va ** 2 + vb ** 2
                    mn_s2 = float(np.min(s2))
                    sd_s2 = float(np.std(s2))
                    b_ops.append(("max", np.maximum(va, vb), None, [sp_a.to_dict(), sp_b.to_dict()]))
                    b_ops.append(("min", np.minimum(va, vb), None, [sp_a.to_dict(), sp_b.to_dict()]))
                    b_ops.append(("l2_norm", np.sqrt(s2), None, [sp_a.to_dict(), sp_b.to_dict()]))
                    if not in_log_chart:
                        b_ops.append(("sum_sq", s2, None, [sp_a.to_dict(), sp_b.to_dict()]))
                    if mn_s2 > 1e-12 and mn_s2 > 0.05 * sd_s2:
                        fl_s = max(1e-12, 0.5 * mn_s2)
                        b_ops.append(("log_sum_sq", np.log(np.maximum(s2, fl_s)), fl_s, [sp_a.to_dict(), sp_b.to_dict()]))
                        if not in_log_chart:
                            b_ops.append(("inv_sum_sq", 1.0 / np.maximum(s2, fl_s), fl_s, [sp_a.to_dict(), sp_b.to_dict()]))
                for op_name, v_cand, fl_opt, ch_pair in b_ops:
                    sc = _score_vec(v_cand)
                    if sc >= corr_floor:
                        pr = {"op": op_name, "children": ch_pair}
                        if fl_opt is not None:
                            pr["floor"] = fl_opt
                        leaf_idx = sorted(set(sp_a.indices) | set(sp_b.indices))
                        sp_new = make_feature_spec("compose", leaf_idx, params=pr, origin="autonomous")
                        scored.append((round(sc, 6), sp_new))

        scored.sort(key=lambda t: t[0], reverse=True)
        out: List[FeatureSpec] = []
        seen_c: set = set()
        for _sc, sp_c in scored:
            if sp_c.feature_id not in seen_c:
                out.append(sp_c)
                seen_c.add(sp_c.feature_id)
        return out

    # ------------------------------------------------------------------
    # Core Single Round Execution (`step()`) & Continuous Loop (`run()`)
    # ------------------------------------------------------------------
    def step(self, *, X_pool: Optional[Any] = None) -> RoundReport:
        """Execute ONE strictly budgeted, independently gated self-abstraction round."""
        if self.status in ("PAUSED", "AWAITING_HUMAN"):
            raise RuntimeError(f"Cannot call step() while session status is {self.status!r}; call resume() or submit_advice() first.")
        ok_b, b_reason = self.budget.can_run_round()
        if not ok_b:
            self.status = "STOPPED_BUDGET"
            raise RuntimeError(f"Session budget exhausted: {b_reason}")

        t0 = time.perf_counter()
        self.status = "RUNNING"
        self.round_idx += 1
        self.budget.rounds_used += 1

        # 1. Formulate diagnostic questions from current state (strictly train + val_screen!)
        questions = self.formulate_questions(X_pool=X_pool)

        # 2. Collect queued manual/human advice + optionally consult attached Adviser
        round_advices: List[Advice] = []
        while self.pending_advice_queue:
            round_advices.append(self.pending_advice_queue.pop(0))

        consulted_advice: Optional[Advice] = None
        if (
            self.adviser is not None
            and (self.round_idx % self.consult_every == 0)
            and not round_advices
        ):
            ok_adv, _ = self.budget.adviser_budget.can_spend(calls=1)
            if ok_adv:
                ctx = self.inspect()
                consulted_advice = self.adviser.advise(ctx, questions, self.budget.adviser_budget)
                if consulted_advice is not None:
                    if consulted_advice.async_pending:
                        # Asynchronous human consultation: suspend cleanly WITHOUT double-charging a call!
                        dt_wait = time.perf_counter() - t0
                        self.budget.wall_used += dt_wait
                        self.budget.adviser_budget.record_spend(
                            calls=0,
                            wall_seconds=consulted_advice.wall_seconds,
                            cost_usd=consulted_advice.cost_usd,
                            tokens=consulted_advice.tokens_used,
                        )
                        self.status = "AWAITING_HUMAN"
                        self.pending_human_question = questions[0] if questions else None
                        iv = InterventionRecord(
                            round_idx=self.round_idx,
                            advice_id=consulted_advice.advice_id,
                            adviser_name=consulted_advice.adviser_name,
                            adviser_kind=consulted_advice.adviser_kind,
                            category=consulted_advice.category,
                            rationale=consulted_advice.rationale,
                            actions=[a.to_dict() for a in consulted_advice.actions],
                            safety_passed=True,
                            decision="deferred_human",
                            wall_seconds=consulted_advice.wall_seconds,
                            cost_usd=consulted_advice.cost_usd,
                            tokens_used=consulted_advice.tokens_used,
                            notes=str(consulted_advice.metadata),
                        )
                        self.intervention_log.append(iv)
                        self.round_idx -= 1
                        self.budget.rounds_used -= 1
                        splits_now = self._evaluate_mdl_splits(
                            self.active_features, self.weights_, self.bias_, self.resid_std_, self.cov_inv_
                        )
                        return RoundReport(
                            round_idx=self.round_idx,
                            status=self.status,
                            val_metrics=evaluate_predictor_f45(
                                self, self.X_val[self._val_screen_idx], self.y_val[self._val_screen_idx],
                                cat_threshold=self.cat_threshold, task=self.task,
                            ),
                            val_screen_mdl_bits=splits_now["val_screen_mdl_bits"],
                            val_confirm_mdl_bits=splits_now["val_confirm_mdl_bits"],
                            n_active_features=len(self.active_features),
                            candidates_tested_this_round=0,
                            cumulative_candidates_tested=self.cumulative_candidates_tested,
                            kraft_margin_bits=0.0,
                            questions=questions,
                            interventions=[iv],
                            stall_streak=self.stall_streak,
                            wall_seconds=dt_wait,
                        )
                    n_calls_spent = max(1, int(consulted_advice.metadata.get("calls_consumed", 1)))
                    self.budget.adviser_budget.record_spend(
                        calls=n_calls_spent,
                        wall_seconds=consulted_advice.wall_seconds,
                        cost_usd=consulted_advice.cost_usd,
                        tokens=consulted_advice.tokens_used,
                    )
                    round_advices.append(consulted_advice)

        # 3. Validate & apply declarative non-acceptance actions (strategy / prior / EKI / proposals)
        advised_features: List[Tuple[FeatureSpec, Advice]] = []
        round_interventions: List[InterventionRecord] = []
        requested_pause = False

        for adv in round_advices:
            safe, s_reason = validate_advice_safety(adv, n_features=self.n_features)
            if not safe:
                iv = InterventionRecord(
                    round_idx=self.round_idx,
                    advice_id=adv.advice_id,
                    adviser_name=adv.adviser_name,
                    adviser_kind=adv.adviser_kind,
                    category=adv.category,
                    rationale=adv.rationale,
                    actions=[a.to_dict() for a in adv.actions],
                    safety_passed=False,
                    decision="safety_blocked",
                    wall_seconds=adv.wall_seconds,
                    cost_usd=adv.cost_usd,
                    tokens_used=adv.tokens_used,
                    notes=s_reason,
                )
                self.intervention_log.append(iv)
                round_interventions.append(iv)
                continue

            has_feature_proposals = False
            for act in adv.actions:
                if act.action_type == "update_strategy":
                    valid_p = {k: v for k, v in act.params.items() if k in self.strategy}
                    if valid_p:
                        self.update_strategy(**valid_p)
                elif act.action_type == "update_prior":
                    merged = self.prior.to_dict()
                    merged.update({k: v for k, v in act.params.items() if k in merged})
                    self.update_prior(merged)
                elif act.action_type == "propose_eki_candidate":
                    sp = make_feature_spec(
                        kind=str(act.params["kind"]),
                        indices=act.params["indices"],
                        params=act.params.get("params"),
                        origin=f"adviser:{adv.adviser_name}",
                    )
                    self.add_eki_candidates([sp])
                    advised_features.append((sp, adv))
                    has_feature_proposals = True
                elif act.action_type == "propose_feature":
                    sp = make_feature_spec(
                        kind=str(act.params["kind"]),
                        indices=act.params["indices"],
                        params=act.params.get("params"),
                        origin=f"adviser:{adv.adviser_name}",
                    )
                    advised_features.append((sp, adv))
                    has_feature_proposals = True
                elif act.action_type == "pause":
                    requested_pause = True
                elif act.action_type == "rollback":
                    cid = str(act.params.get("checkpoint_id", ""))
                    if cid in self._checkpoints:
                        dt_rb = time.perf_counter() - t0
                        self.budget.wall_used += dt_rb
                        self.rollback(cid)
                        splits_rb = self._evaluate_mdl_splits(
                            self.active_features, self.weights_, self.bias_, self.resid_std_, self.cov_inv_
                        )
                        return RoundReport(
                            round_idx=self.round_idx,
                            status=self.status,
                            val_metrics=evaluate_predictor_f45(
                                self, self.X_val[self._val_screen_idx], self.y_val[self._val_screen_idx],
                                cat_threshold=self.cat_threshold, task=self.task,
                            ),
                            val_screen_mdl_bits=splits_rb["val_screen_mdl_bits"],
                            val_confirm_mdl_bits=splits_rb["val_confirm_mdl_bits"],
                            n_active_features=len(self.active_features),
                            candidates_tested_this_round=0,
                            cumulative_candidates_tested=self.cumulative_candidates_tested,
                            kraft_margin_bits=0.0,
                            questions=questions,
                            interventions=list(round_interventions),
                            stall_streak=self.stall_streak,
                            wall_seconds=dt_rb,
                        )

            if not has_feature_proposals:
                iv = InterventionRecord(
                    round_idx=self.round_idx,
                    advice_id=adv.advice_id,
                    adviser_name=adv.adviser_name,
                    adviser_kind=adv.adviser_kind,
                    category=adv.category,
                    rationale=adv.rationale,
                    actions=[a.to_dict() for a in adv.actions],
                    safety_passed=True,
                    decision="applied_strategy",
                    wall_seconds=adv.wall_seconds,
                    cost_usd=adv.cost_usd,
                    tokens_used=adv.tokens_used,
                    notes="strategy/prior/control applied",
                )
                self.intervention_log.append(iv)
                round_interventions.append(iv)

        # 4. Assemble full candidate pool (advised + autonomous) with cumulative search accounting!
        auto_cands = self._generate_autonomous_candidates()
        active_ids = {sp.feature_id for sp in self.active_features}
        cand_pool: List[Tuple[FeatureSpec, Optional[Advice]]] = []
        seen_ids = set(active_ids)
        for sp, adv in advised_features:
            if sp.feature_id not in seen_ids and sp.feature_id not in self._rejected_ids:
                cand_pool.append((sp, adv))
                seen_ids.add(sp.feature_id)
        for sp in auto_cands:
            if sp.feature_id not in seen_ids:
                cand_pool.append((sp, None))
                seen_ids.add(sp.feature_id)

        # Enforce remaining candidate budget strictly
        if self.budget.max_total_candidates is not None:
            rem_c = max(0, self.budget.max_total_candidates - self.budget.candidates_used)
            cand_pool = cand_pool[:rem_c]

        n_tested = len(cand_pool)
        self.cumulative_candidates_tested += n_tested
        self.budget.candidates_used += n_tested

        # 5. INDEPENDENT TWO-STAGE ACCEPTANCE GATE (STRICT `val_screen` -> STRICT `val_confirm` ISOLATION!)
        # `val_confirm` is NEVER shown to advisers or used to rank candidates; ONLY the single top
        # screened candidate (K_out = 1) touches `val_confirm` under monotonic Law-2 anytime Kraft!
        self._kraft_eval_step += 1
        cur_splits = self._evaluate_mdl_splits(
            self.active_features, self.weights_, self.bias_, self.resid_std_, self.cov_inv_
        )
        kraft_margin = (
            kraft_warp_margin_bits(k_out=1, warp_idx=self._kraft_eval_step, alpha_warp=self.kraft_alpha)
            if self.strategy.get("gate_mode", "kraft") == "kraft"
            else 2.0
        )

        # Screen candidates strictly without peeking at `val_confirm`!
        # In compact-binary `_train_ranked_full_val_confirm` mode (BUG-010 fix), rank strictly
        # on `X_train` penalized BIC (0 access to `X_val`!) so 100% of `X_val` serves as
        # strictly untouched `val_confirm` for the single `K_out = 1` top candidate.
        screened: List[Tuple[float, FeatureSpec, Optional[Advice], Tuple[np.ndarray, float, float, np.ndarray], Dict[str, float]]] = []
        if self._train_ranked_full_val_confirm:
            A_tr0 = self._build_design(self.X_train, self.active_features)
            p_tr0 = _sigmoid_clip(A_tr0 @ np.concatenate([self.weights_, np.array([self.bias_], dtype=np.float64)]))
            tr_nll0 = _bernoulli_nll_bits(self.y_train, p_tr0)
            bic_pen = 0.5 * math.log2(max(len(self.y_train), 2))
            for sp, adv in cand_pool:
                trial_feats = list(self.active_features) + [sp]
                fit_params = self._fit_ridge(trial_feats)
                A_tr = self._build_design(self.X_train, trial_feats)
                p_tr = _sigmoid_clip(A_tr @ np.concatenate([fit_params[0], np.array([fit_params[1]], dtype=np.float64)]))
                delta_screen = (_bernoulli_nll_bits(self.y_train, p_tr) - tr_nll0) + bic_pen + sp.struct_bits
                sp_splits = self._evaluate_mdl_splits(trial_feats, *fit_params)
                screened.append((round(delta_screen, 9), sp, adv, fit_params, sp_splits))
        else:
            for sp, adv in cand_pool:
                trial_feats = list(self.active_features) + [sp]
                fit_params = self._fit_ridge(trial_feats)
                sp_splits = self._evaluate_mdl_splits(trial_feats, *fit_params)
                delta_screen = sp_splits["val_screen_mdl_bits"] - cur_splits["val_screen_mdl_bits"]
                screened.append((round(delta_screen, 9), sp, adv, fit_params, sp_splits))
        screened.sort(key=lambda t: t[0])

        accepted_ids: List[str] = []
        rejected_ids: List[str] = []
        advised_outcome_map: Dict[str, Tuple[bool, float, float]] = {}

        if screened:
            # Independent confirmation strictly on untouched `val_confirm` (ZERO `val_screen` mixing!):
            # Since `best_params` is fitted strictly on `X_train` and selected strictly on `val_screen`,
            # `delta_nll_cf` is a genuine out-of-sample log-likelihood ratio on `val_confirm` (K_out = 1).
            delta_sc, best_sp, best_adv, best_params, best_splits = screened[0]
            delta_cf_mdl = best_splits["val_confirm_mdl_bits"] - cur_splits["val_confirm_mdl_bits"]
            delta_model_bits = best_splits["model_bits"] - cur_splits["model_bits"]
            delta_nll_cf = delta_cf_mdl - delta_model_bits
            delta_rmse = best_splits["val_confirm_rmse"] - cur_splits["val_confirm_rmse"]

            # Strictly isolated acceptance (Law-2 Zero-Val-Peeking Kraft on untouched `val_confirm`):
            #   (1) Screening improvement on `val_screen` (`delta_sc_gate < -1.0`), AND
            #   (2) strictly independent `val_confirm` out-of-sample NLL gain clears exact Law-2
            #       telescoping Kraft threshold `log2(2 * 1 * k * (k+1) / alpha)` with lower RMSE!
            # BUG-018: On split binary `val_screen`/`val_confirm`, charging full `delta_model_bits`
            # (+8..+12b) inside small imbalanced `val_screen` double-penalizes rules that already
            # improve out-of-sample screen NLL AND clear exact Law-2 Kraft on untouched `val_confirm`.
            # Keep `val_screen_mdl_bits` for Occam ranking, but gate binary `val_screen` on screen NLL.
            confirm_req_bits = kraft_margin
            delta_sc_gate = (
                (delta_sc - delta_model_bits)
                if (self._is_binary_target and not self._train_ranked_full_val_confirm)
                else delta_sc
            )
            accepted = bool(
                (delta_sc_gate < -1.0)
                and (delta_nll_cf < -confirm_req_bits)
                and (delta_rmse < 0.0)
            )

            self.revision_history.append(
                RevisionRecord(
                    step=self.round_idx,
                    op=f"add_{best_sp.kind}",
                    accepted=accepted,
                    added_ids=(best_sp.feature_id,) if accepted else (),
                    delta_mdl_bits=float(delta_nll_cf),
                    gate_name=f"session_val_confirm_law2_{self.strategy.get('gate_mode', 'kraft')}",
                    reason=f"origin={best_sp.origin}, delta_screen={delta_sc:.2f}b, delta_nll_confirm={delta_nll_cf:.2f}b, req={confirm_req_bits:.2f}b",
                )
            )
            if accepted:
                self.active_features.append(best_sp)
                self.weights_, self.bias_, self.resid_std_, self.cov_inv_ = best_params
                accepted_ids.append(best_sp.feature_id)
                self.stall_streak = 0
                cur_splits = best_splits
                if bool(self.strategy.get("enable_prune_replace", False)) and len(self.active_features) >= 2:
                    cur_splits = self._try_backward_prune(cur_splits)
            else:
                # Optional MDL 1-for-1 swap: if adding failed, check if replacing an earlier greedy
                # feature with a screened candidate improves BOTH val_screen & untouched val_confirm!
                swapped = False
                if bool(self.strategy.get("enable_prune_replace", False)) and self.active_features and screened:
                    swapped, cur_splits = self._try_one_for_one_swap(screened[:4], cur_splits, kraft_margin)
                if swapped:
                    self.stall_streak = 0
                else:
                    rejected_ids.append(best_sp.feature_id)
                    self._rejected_ids.add(best_sp.feature_id)
                    self.stall_streak += 1

            if best_adv is not None:
                advised_outcome_map[best_adv.advice_id] = (accepted, delta_nll_cf, delta_rmse)

        else:
            self.stall_streak += 1

        # Record provenance for ALL feature-proposing advices (preserving unsuccessful/misleading ones!)
        logged_adv_ids = set()
        for sp, adv in advised_features:
            if adv.advice_id in logged_adv_ids:
                continue
            logged_adv_ids.add(adv.advice_id)
            if adv.advice_id in advised_outcome_map:
                acc_flag, d_mdl, d_rmse = advised_outcome_map[adv.advice_id]
                dec = "accepted" if acc_flag else "rejected"
                note = f"feature={sp.feature_id} {'passed' if acc_flag else 'failed'} independent val_confirm Kraft gate"
            else:
                # Proposed feature did not win #1 on val_screen this round; log as deferred/unselected
                # WITHOUT permanently blacklisting it in `_rejected_ids` (only val_confirm failures are blacklisted!)
                d_mdl = None
                d_rmse = None
                dec = "rejected"
                note = f"feature={sp.feature_id} outranked on val_screen this round; not adopted"
                rejected_ids.append(sp.feature_id)
            iv = InterventionRecord(
                round_idx=self.round_idx,
                advice_id=adv.advice_id,
                adviser_name=adv.adviser_name,
                adviser_kind=adv.adviser_kind,
                category=adv.category,
                rationale=adv.rationale,
                actions=[a.to_dict() for a in adv.actions],
                safety_passed=True,
                decision=dec,
                delta_val_mdl_bits=d_mdl,
                delta_val_rmse=d_rmse,
                kraft_margin_bits=kraft_margin,
                wall_seconds=adv.wall_seconds,
                cost_usd=adv.cost_usd,
                tokens_used=adv.tokens_used,
                notes=note,
            )
            self.intervention_log.append(iv)
            round_interventions.append(iv)

        # 6. Optuna / Ask-Tell feedback strictly from `val_screen` (NEVER leak `val_confirm`!)
        if consulted_advice is not None and self.adviser is not None:
            obs_fn = getattr(self.adviser, "observe_outcome", None)
            if callable(obs_fn):
                obs_fn(
                    consulted_advice.advice_id,
                    {
                        "round_idx": self.round_idx,
                        "val_screen_mdl_bits": cur_splits["val_screen_mdl_bits"],
                        "val_screen_rmse": cur_splits["val_screen_rmse"],
                        "accepted_feature_ids": list(accepted_ids),
                        "rejected_feature_ids": list(rejected_ids),
                    },
                )

        dt = time.perf_counter() - t0
        self.budget.wall_used += dt
        if requested_pause:
            self.status = "PAUSED"
        elif self.stall_streak >= int(self.strategy.get("max_stall_rounds", 4)):
            self.status = "COMPLETED"
        elif not self.budget.can_run_round()[0]:
            self.status = "STOPPED_BUDGET"
        else:
            self.status = "READY"

        rep = RoundReport(
            round_idx=self.round_idx,
            status=self.status,
            val_metrics=evaluate_predictor_f45(
                self, self.X_val[self._val_screen_idx], self.y_val[self._val_screen_idx],
                cat_threshold=self.cat_threshold, task=self.task,
            ),
            val_screen_mdl_bits=cur_splits["val_screen_mdl_bits"],
            val_confirm_mdl_bits=cur_splits["val_confirm_mdl_bits"],
            n_active_features=len(self.active_features),
            candidates_tested_this_round=n_tested,
            cumulative_candidates_tested=self.cumulative_candidates_tested,
            kraft_margin_bits=kraft_margin,
            accepted_feature_ids=accepted_ids,
            rejected_feature_ids=rejected_ids,
            questions=questions,
            interventions=round_interventions,
            stall_streak=self.stall_streak,
            wall_seconds=dt,
        )
        self.round_history.append(rep)
        return rep

    def _try_backward_prune(self, cur_splits: Dict[str, float]) -> Dict[str, float]:
        """Strictly val_confirm-gated MDL backward pruning: drop any redundant active feature
        whose removal lowers BOTH `val_screen_mdl_bits` and untouched `val_confirm_mdl_bits`."""
        while len(self.active_features) >= 2:
            best_drop = None
            for idx_d in range(len(self.active_features)):
                trial = [sp for k, sp in enumerate(self.active_features) if k != idx_d]
                fp = self._fit_ridge(trial)
                sp_s = self._evaluate_mdl_splits(trial, *fp)
                d_sc = sp_s["val_screen_mdl_bits"] - cur_splits["val_screen_mdl_bits"]
                if d_sc < -0.5 and (best_drop is None or d_sc < best_drop[0]):
                    best_drop = (d_sc, idx_d, trial, fp, sp_s)
            if best_drop is None:
                break
            _d_sc, idx_d, trial, fp, sp_s = best_drop
            d_cf = sp_s["val_confirm_mdl_bits"] - cur_splits["val_confirm_mdl_bits"]
            if d_cf < -0.5:
                removed_sp = self.active_features[idx_d]
                self.active_features = trial
                self.weights_, self.bias_, self.resid_std_, self.cov_inv_ = fp
                cur_splits = sp_s
                self.revision_history.append(
                    RevisionRecord(
                        step=self.round_idx,
                        op="prune_redundant",
                        accepted=True,
                        removed_ids=(removed_sp.feature_id,),
                        delta_mdl_bits=float(d_cf),
                        gate_name="session_val_confirm_backward_prune",
                        reason=f"pruned redundant {removed_sp.feature_id}, delta_confirm_mdl={d_cf:.2f}b",
                    )
                )
            else:
                break
        return cur_splits

    def _try_one_for_one_swap(
        self,
        top_screened: Sequence[Tuple[float, FeatureSpec, Optional[Advice], Any, Dict[str, float]]],
        cur_splits: Dict[str, float],
        kraft_margin: float,
    ) -> Tuple[bool, Dict[str, float]]:
        """Strictly val_confirm-gated 1-for-1 swap: trade an earlier greedy feature for a cleaner
        replacement if BOTH `val_screen_mdl_bits` and untouched `val_confirm` improve!"""
        best_swap = None
        for _dsc, cand_sp, _adv, _fp, _sp_s in top_screened:
            for idx_old in range(len(self.active_features)):
                trial = [cand_sp if k == idx_old else sp for k, sp in enumerate(self.active_features)]
                fp = self._fit_ridge(trial)
                sp_s = self._evaluate_mdl_splits(trial, *fp)
                d_sc = sp_s["val_screen_mdl_bits"] - cur_splits["val_screen_mdl_bits"]
                if d_sc < -1.0 and (best_swap is None or d_sc < best_swap[0]):
                    best_swap = (d_sc, idx_old, cand_sp, trial, fp, sp_s)
        if best_swap is None:
            return False, cur_splits
        _dsc, idx_old, cand_sp, trial, fp, sp_s = best_swap
        d_cf_mdl = sp_s["val_confirm_mdl_bits"] - cur_splits["val_confirm_mdl_bits"]
        d_cf_rmse = sp_s["val_confirm_rmse"] - cur_splits["val_confirm_rmse"]
        if (d_cf_mdl < -kraft_margin) and (d_cf_rmse < 0.0):
            old_sp = self.active_features[idx_old]
            self.active_features = trial
            self.weights_, self.bias_, self.resid_std_, self.cov_inv_ = fp
            self.revision_history.append(
                RevisionRecord(
                    step=self.round_idx,
                    op=f"swap_{old_sp.kind}_to_{cand_sp.kind}",
                    accepted=True,
                    added_ids=(cand_sp.feature_id,),
                    removed_ids=(old_sp.feature_id,),
                    delta_mdl_bits=float(d_cf_mdl),
                    gate_name="session_val_confirm_swap_kraft",
                    reason=f"swapped {old_sp.feature_id} -> {cand_sp.feature_id}, delta_confirm_mdl={d_cf_mdl:.2f}b",
                )
            )
            return True, sp_s
        return False, cur_splits

    def _try_automatic_log_lens(self, *, max_rounds: int) -> bool:
        """Strictly val_confirm-gated Jacobian-exact Log Lens competition for strictly positive targets.

        Fits an isolated sibling `SANSession` in `target_chart='log'` on the exact same
        `train / val_screen / val_confirm` split, and adopts it ONLY if:
          1. It discovers >= 1 active feature (never switches on shuffled positive noise!),
          2. Untouched `val_confirm` Jacobian-corrected raw-y NLL improves by > Law-2 Kraft margin, AND
          3. Untouched `val_confirm` raw-y RMSE strictly improves!
        """
        if (
            self.target_chart != "raw"
            or self._is_binary_target
            or float(np.min(self.y_train)) <= 0.0
            or float(np.min(self.y_val)) <= 0.0
        ):
            return False
        cur_splits = self._evaluate_mdl_splits(
            self.active_features, self.weights_, self.bias_, self.resid_std_, self.cov_inv_
        )
        # Always let the isolated log-chart sibling compete fairly on untouched val_confirm
        # (even if a complicated multi-term raw polynomial approximated a 1-term log/exp law!)

        sib_strat = dict(self.strategy)
        sib_strat["enable_log_lens"] = False  # prevent nested recursion
        if sib_strat.get("rich_primitives") == "on_demand":
            sib_strat["rich_primitives"] = True
            sib_strat["enable_composition"] = True
        sib_budget = SessionBudget(
            max_rounds=max(4, int(max_rounds)),
            max_wall_seconds=self.budget.max_wall_seconds,
            max_total_candidates=self.budget.max_total_candidates,
        )
        sib = SANSession(
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            prior=self.prior.to_dict() if not self.prior.is_empty() else None,
            budget=sib_budget,
            strategy=sib_strat,
            kraft_alpha=self.kraft_alpha,
            val_confirm_frac=self.val_confirm_frac,
            feature_names=self.feature_names,
            feature_units=self.feature_units,
            target_chart="log",
            cat_threshold=self.cat_threshold,
            seed=self.seed,
        )
        # Guarantee identical val_screen / val_confirm split (including val_groups!)
        sib._val_screen_idx = self._val_screen_idx.copy()
        sib._val_confirm_idx = self._val_confirm_idx.copy()
        sib._refit_model()
        sib.run(max_rounds=max(4, int(max_rounds)))

        if not sib.active_features:
            return False

        sib_splits = sib._evaluate_mdl_splits(
            sib.active_features, sib.weights_, sib.bias_, sib.resid_std_, sib.cov_inv_
        )
        self._kraft_eval_step += 1
        req_bits = kraft_warp_margin_bits(k_out=1, warp_idx=self._kraft_eval_step, alpha_warp=self.kraft_alpha)
        delta_cf_mdl = sib_splits["val_confirm_mdl_bits"] - cur_splits["val_confirm_mdl_bits"]
        delta_cf_rmse = sib_splits["val_confirm_rmse"] - cur_splits["val_confirm_rmse"]
        # Multi-scale relative/log-RMSE check (BUG-008 fix!): when y spans >= 5x dynamic range
        # (e.g. earthquakes 1500..5 or GDP $0.5B..$20,000B), unweighted raw MSE is dominated 99%
        # by the largest 1% of points; allow exact Jacobian NLL bits + log-space RMSE improvement!
        y_cf = self.y_val[self._val_confirm_idx]
        dyn_ratio = float(np.max(y_cf)) / max(float(np.min(y_cf)), 1e-12)
        p_raw_cf = np.maximum(self.predict(self.X_val[self._val_confirm_idx]).mean, 1e-12)
        p_sib_cf = np.maximum(sib.predict(self.X_val[self._val_confirm_idx]).mean, 1e-12)
        log_rmse_raw = float(math.sqrt(float(np.mean((np.log(y_cf) - np.log(p_raw_cf)) ** 2))))
        log_rmse_sib = float(math.sqrt(float(np.mean((np.log(y_cf) - np.log(p_sib_cf)) ** 2))))
        err_improved = (delta_cf_rmse < 0.0) or (dyn_ratio >= 5.0 and log_rmse_sib < log_rmse_raw * 0.90)
        accepted = bool((delta_cf_mdl < -req_bits) and err_improved)
        self.revision_history.append(
            RevisionRecord(
                step=self.round_idx,
                op="switch_target_chart_log",
                accepted=accepted,
                added_ids=tuple(sp.feature_id for sp in sib.active_features) if accepted else (),
                delta_mdl_bits=float(delta_cf_mdl),
                gate_name="session_val_confirm_log_lens_jacobian",
                reason=f"delta_confirm_mdl={delta_cf_mdl:.2f}b, req={req_bits:.2f}b, delta_rmse={delta_cf_rmse:+.5f}",
            )
        )
        if accepted:
            self.checkpoint("pre_log_lens")
            self.target_chart = "log"
            self.active_features = list(sib.active_features)
            self._feature_scales = dict(sib._feature_scales)
            self.weights_ = sib.weights_.copy()
            self.bias_ = float(sib.bias_)
            self.resid_std_ = float(sib.resid_std_)
            self.cov_inv_ = sib.cov_inv_.copy()
            self.cumulative_candidates_tested += sib.cumulative_candidates_tested
        return accepted

    def run(self, *, max_rounds: Optional[int] = None, X_pool: Optional[Any] = None) -> List[RoundReport]:
        """Execute continuously until completion, budget limit, `PAUSED`, or `AWAITING_HUMAN`."""
        executed: List[RoundReport] = []
        limit = int(max_rounds) if max_rounds is not None else self.budget.max_rounds
        for _ in range(limit):
            if self.status in ("PAUSED", "AWAITING_HUMAN", "COMPLETED", "STOPPED_BUDGET"):
                break
            if not self.budget.can_run_round()[0]:
                self.status = "STOPPED_BUDGET"
                break
            rep = self.step(X_pool=X_pool)
            executed.append(rep)
            if rep.status in ("PAUSED", "AWAITING_HUMAN", "COMPLETED", "STOPPED_BUDGET"):
                break
        # Automatic Jacobian-exact Log Lens competition when enabled & session finished cleanly
        if (
            self.status not in ("PAUSED", "AWAITING_HUMAN")
            and self.target_chart == "raw"
            and (
                bool(self.strategy.get("enable_log_lens", False))
                or bool(self.strategy.get("rich_primitives", False))
            )
        ):
            self._try_automatic_log_lens(max_rounds=limit)
        return executed

    # ------------------------------------------------------------------
    # Checkpointing, Rollback & Pure-JSON Persistent Save / Exact Load
    # ------------------------------------------------------------------
    def _state_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SESSION_SCHEMA_VERSION,
            "session_id": self.session_id,
            "task": self.task,
            "seed": self.seed,
            "rng_state": self.rng.bit_generator.state,
            "n_features": self.n_features,
            "feature_names": list(self.feature_names),
            "kraft_alpha": self.kraft_alpha,
            "val_confirm_frac": self.val_confirm_frac,
            "cat_threshold": self.cat_threshold,
            "consult_every": self.consult_every,
            "val_screen_idx": self._val_screen_idx.tolist(),
            "val_confirm_idx": self._val_confirm_idx.tolist(),
            "status": self.status,
            "round_idx": self.round_idx,
            "kraft_eval_step": self._kraft_eval_step,
            "stall_streak": self.stall_streak,
            "cumulative_candidates_tested": self.cumulative_candidates_tested,
            "strategy": dict(self.strategy),
            "prior": self.prior.to_dict(),
            "budget": self.budget.to_dict(),
            "eki_candidates": [sp.to_dict() for sp in self.eki_candidates],
            "active_features": [sp.to_dict() for sp in self.active_features],
            "feature_scales": dict(self._feature_scales),
            "feature_units": None if self.feature_units is None else list(self.feature_units),
            "target_chart": self.target_chart,
            "weights": self.weights_.tolist(),
            "bias": float(self.bias_),
            "resid_std": float(self.resid_std_),
            "cov_inv": self.cov_inv_.tolist(),
            "rejected_ids": sorted(self._rejected_ids),
            "pending_advice_queue": [a.to_dict() for a in self.pending_advice_queue],
            "pending_human_question": (
                None if self.pending_human_question is None else self.pending_human_question.to_dict()
            ),
            "round_history": [r.to_dict() for r in self.round_history],
            "intervention_log": [iv.to_dict() for iv in self.intervention_log],
            "revision_history": self.revision_history.to_list(),
        }

    def _restore_state_dict(
        self,
        st: Dict[str, Any],
        *,
        preserve_audit_log: bool = False,
        preserve_expenditure: bool = False,
    ) -> None:
        old_iv = list(self.intervention_log) if preserve_audit_log else None
        old_budget = copy.deepcopy(self.budget) if preserve_expenditure else None
        old_cum_cands = int(self.cumulative_candidates_tested) if preserve_expenditure else 0
        old_kraft_step = int(self._kraft_eval_step) if preserve_expenditure else 0
        self.rng = np.random.default_rng(int(st["seed"]))
        self.rng.bit_generator.state = copy.deepcopy(st["rng_state"])
        self._val_screen_idx = np.asarray(st["val_screen_idx"], dtype=np.int64)
        self._val_confirm_idx = np.asarray(st["val_confirm_idx"], dtype=np.int64)
        if "task" in st:
            self.task = str(st["task"])
        if "feature_names" in st:
            self.feature_names = [str(nm) for nm in st["feature_names"]]
        if "feature_units" in st:
            fu = st["feature_units"]
            self.feature_units = None if fu is None else [None if u is None else str(u) for u in fu]
        if "target_chart" in st:
            self.target_chart = str(st["target_chart"])
        self.status = str(st["status"])
        self.round_idx = int(st["round_idx"])
        self._kraft_eval_step = max(old_kraft_step, int(st.get("kraft_eval_step", self.round_idx)))
        self.stall_streak = int(st["stall_streak"])
        self.cumulative_candidates_tested = max(old_cum_cands, int(st["cumulative_candidates_tested"]))
        self.strategy = dict(st["strategy"])
        self.prior = StructurePrior.from_spec(st["prior"]) or StructurePrior()
        restored_budget = SessionBudget.from_dict(st["budget"])
        if old_budget is not None:
            # Expenditure & cumulative search accounting are STRICTLY MONOTONIC across rollbacks!
            restored_budget.rounds_used = max(restored_budget.rounds_used, old_budget.rounds_used)
            restored_budget.wall_used = max(restored_budget.wall_used, old_budget.wall_used)
            restored_budget.candidates_used = max(restored_budget.candidates_used, old_budget.candidates_used)
            ab_old = old_budget.adviser_budget
            ab_new = restored_budget.adviser_budget
            ab_new.calls_used = max(ab_new.calls_used, ab_old.calls_used)
            ab_new.wall_used = max(ab_new.wall_used, ab_old.wall_used)
            ab_new.cost_usd_used = max(ab_new.cost_usd_used, ab_old.cost_usd_used)
            ab_new.tokens_used = max(ab_new.tokens_used, ab_old.tokens_used)
        self.budget = restored_budget
        self.eki_candidates = [FeatureSpec.from_dict(d) for d in st["eki_candidates"]]
        self.active_features = [FeatureSpec.from_dict(d) for d in st["active_features"]]
        self._feature_scales = {str(k): float(v) for k, v in st["feature_scales"].items()}
        self._col_cache_tr = {}
        self._col_cache_va = {}
        self.weights_ = np.asarray(st["weights"], dtype=np.float64)
        self.bias_ = float(st["bias"])
        self.resid_std_ = float(st["resid_std"])
        self.cov_inv_ = np.asarray(st["cov_inv"], dtype=np.float64)
        self._rejected_ids = set(st.get("rejected_ids", []))
        self.pending_advice_queue = [Advice.from_dict(a) for a in st.get("pending_advice_queue", [])]
        phq = st.get("pending_human_question")
        self.pending_human_question = None if phq is None else Question.from_dict(phq)
        self.round_history = [RoundReport.from_dict(r) for r in st.get("round_history", [])]
        self.revision_history = RevisionHistory(
            records=[
                RevisionRecord(
                    step=int(r["step"]),
                    op=str(r["op"]),
                    accepted=bool(r["accepted"]),
                    added_ids=tuple(r.get("added_ids", ())),
                    removed_ids=tuple(r.get("removed_ids", ())),
                    delta_mdl_bits=r.get("delta_mdl_bits"),
                    gate_name=r.get("gate_name"),
                    reason=str(r.get("reason", "")),
                    checkpoint_id=r.get("checkpoint_id"),
                    extra=dict(r.get("extra", {})),
                )
                for r in st.get("revision_history", [])
            ]
        )
        if old_iv is not None:
            self.intervention_log = old_iv
        else:
            self.intervention_log = [InterventionRecord.from_dict(iv) for iv in st.get("intervention_log", [])]

    def checkpoint(self, label: Optional[str] = None) -> str:
        """Create a named immutable JSON-safe checkpoint and return its `checkpoint_id`."""
        cid = str(label or f"ckpt_r{self.round_idx}_{len(self._checkpoints)}")
        self._checkpoints[cid] = copy.deepcopy(self._state_dict())
        return cid

    def list_checkpoints(self) -> List[str]:
        """Return sorted IDs of all saved reversible checkpoints."""
        return sorted(self._checkpoints.keys())

    def rollback(self, snapshot: Any) -> None:
        """Roll back session state to a named `checkpoint_id` (or raw state dict).

        Preserves the full `intervention_log` and appends an explicit `"rolled_back"` audit record
        so unsuccessful interventions are never erased from the scientific record!
        """
        if isinstance(snapshot, str):
            if snapshot not in self._checkpoints:
                raise KeyError(f"Unknown checkpoint_id={snapshot!r}; available={sorted(self._checkpoints.keys())}")
            st = self._checkpoints[snapshot]
            cid = snapshot
        elif isinstance(snapshot, dict):
            st = snapshot
            cid = "inline_dict"
        else:
            raise TypeError(f"Expected checkpoint_id str or dict, got {type(snapshot).__name__}")

        from_round = self.round_idx
        self._restore_state_dict(st, preserve_audit_log=True, preserve_expenditure=True)
        self.intervention_log.append(
            InterventionRecord(
                round_idx=self.round_idx,
                advice_id=f"rb_{uuid.uuid4().hex[:8]}",
                adviser_name="session_control",
                adviser_kind="custom",
                category="pause_or_rollback",
                rationale=f"Rolled back from round {from_round} to checkpoint {cid!r}",
                actions=[{"action_type": "rollback", "params": {"checkpoint_id": cid}}],
                safety_passed=True,
                decision="rolled_back",
                notes=f"restored_round={self.round_idx}",
            )
        )

    def save(self, path: str | Path) -> Path:
        """Persist session state & checkpoints to pure JSON (zero pickle, safe to share/inspect)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state": self._state_dict(),
            "checkpoints": self._checkpoints,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        adviser: Optional[Adviser] = None,
    ) -> "SANSession":
        """Restore a persisted JSON `SANSession` for exact deterministic continuation."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        st = raw["state"]
        sess = cls(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            adviser=adviser,
            prior=st["prior"],
            budget=SessionBudget.from_dict(st["budget"]),
            strategy=st["strategy"],
            kraft_alpha=float(st["kraft_alpha"]),
            val_confirm_frac=float(st["val_confirm_frac"]),
            cat_threshold=float(st["cat_threshold"]),
            consult_every=int(st["consult_every"]),
            task=str(st.get("task", "auto")),
            session_id=str(st["session_id"]),
            seed=int(st["seed"]),
        )
        sess._restore_state_dict(st, preserve_audit_log=False)
        sess._checkpoints = dict(raw.get("checkpoints", {}))
        return sess


__all__ = [
    "SANSession",
    "SESSION_SCHEMA_VERSION",
    "eval_feature_spec",
    "make_feature_spec",
]
