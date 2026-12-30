"""Thin optional bridge to independently installable `jutaipal/autoseed_graph`.

Architectural contract:
  - `autoseed_graph` remains an independently installable package (`numpy` + `networkx`
    + optional C/OpenMP `fastmotifs`) with ZERO dependency on `san` or `torch`.
  - `san.autoseed` loads `autoseed_graph` lazily on demand:
      1. Standard installed import (`import autoseed_graph`),
      2. Optional environment override `SAN_AUTOSEED_GRAPH_PATH` / `AUTOSEED_GRAPH_PATH`,
      3. Optional relative sibling repo checkout (`../autoseed_graph`), if enabled.
    Zero hardcoded user-specific paths! If unavailable, raises `OptionalDependencyError`.
  - Exposes:
      - `LayerCakeAbstractor`: wraps `autoseed_graph.layer_cake_fit_{binary,multiclass,gaussian}`
        as a pure `san.core.Predictor` + `Learner` + `HasRules` + `HasDescriptionLength`,
        enabling direct composition with `san.itsa.DynamicReversibleITSA` and `san.eval`.
      - `AutoseedMotifProposer`: implements `san.core.FeatureProposer` for `kmer_nd` 2D patches
        and `fastmotifs` labelled graphs, plugging into `san.asa` without rewriting ASA internals.
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.core.types import (
    AbstractionReport,
    CandidateProposal,
    CostReport,
    DescriptionLength,
    OptionalDependencyError,
    Prediction,
    Provenance,
    ResidualPacket,
    Rule,
)


def load_autoseed_graph(*, allow_sibling_checkout: bool = True) -> Any:
    """Lazily import `autoseed_graph` without hardcoded machine-specific paths."""
    try:
        return importlib.import_module("autoseed_graph")
    except ImportError:
        pass

    candidates: List[Path] = []
    for env_key in ("SAN_AUTOSEED_GRAPH_PATH", "AUTOSEED_GRAPH_PATH"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))
    if allow_sibling_checkout:
        # Repo root is <parent>/san-unified-api (or self-abstracting-networks) -> check <parent>/autoseed_graph
        repo_root = Path(__file__).resolve().parents[2]
        candidates.append(repo_root.parent / "autoseed_graph")

    for cand in candidates:
        if (cand / "autoseed_graph" / "__init__.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            try:
                return importlib.import_module("autoseed_graph")
            except ImportError:
                pass

    raise OptionalDependencyError(
        "Optional package `autoseed_graph` is not installed. "
        "Install it independently (e.g. `pip install -e /path/to/autoseed_graph`) "
        "or set `SAN_AUTOSEED_GRAPH_PATH`."
    )


def is_autoseed_graph_available(*, allow_sibling_checkout: bool = True) -> bool:
    try:
        load_autoseed_graph(allow_sibling_checkout=allow_sibling_checkout)
        return True
    except OptionalDependencyError:
        return False


class LayerCakeAbstractor:
    """SAN `Learner` + pure `Predictor` + `HasRules` wrapper for `autoseed_graph.layer_cake`.

    Enables Layer-Cake models to be evaluated uniformly with `san.eval` and wrapped by
    `san.itsa.DynamicReversibleITSA` at inference time without touching `autoseed_graph` internals.
    """

    def __init__(
        self,
        *,
        task: str = "gaussian",  # "gaussian" | "binary" | "multiclass"
        max_layers: int = 4,
        alpha: float = 0.05,
        null_mode: str = "model_score",
        threshold_mode: str = "max",
        n_null: int = 39,
        seed: int = 0,
        backtrack: bool = False,
        propose_representations: bool = False,
        confounder_cols: Optional[Sequence[int]] = None,
        soft_floor: bool = False,
        fit_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        if task not in ("gaussian", "binary", "multiclass"):
            raise ValueError(f"Unknown task={task!r}; expected 'gaussian', 'binary', or 'multiclass'")
        self.task = task
        self.max_layers = int(max_layers)
        self.alpha = float(alpha)
        self.null_mode = str(null_mode)
        self.threshold_mode = str(threshold_mode)
        self.n_null = int(n_null)
        self.seed = int(seed)
        self.backtrack = bool(backtrack)
        self.propose_representations = bool(propose_representations)
        self.confounder_cols = None if confounder_cols is None else [int(c) for c in confounder_cols]
        self.soft_floor = bool(soft_floor)
        self.fit_kwargs = dict(fit_kwargs or {})

        self.result_: Optional[Dict[str, Any]] = None
        self.feature_names_: List[str] = []
        self.active_indices_: List[int] = []
        self.confounder_ids_: List[int] = []
        self.discovered_ids_: List[int] = []
        self.proposed_features_: List[Dict[str, Any]] = []
        self.weights_: Optional[np.ndarray] = None
        self.bias_: Any = 0.0

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        *,
        X_val: Optional[Any] = None,
        y_val: Optional[Any] = None,
        feature_names: Optional[Sequence[str]] = None,
        rule_bits: Optional[Any] = None,
    ) -> AbstractionReport:
        ag = load_autoseed_graph()
        t0 = time.perf_counter()

        F_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64 if self.task != "multiclass" else np.int64)
        F_va = None if X_val is None else np.asarray(X_val, dtype=np.float64)
        y_va = None if y_val is None else np.asarray(y_val, dtype=np.float64 if self.task != "multiclass" else np.int64)

        self.feature_names_ = (
            list(feature_names) if feature_names is not None else [f"f{i}" for i in range(F_tr.shape[1])]
        )
        kw = dict(self.fit_kwargs)
        kw.setdefault("max_layers", self.max_layers)
        kw.setdefault("alpha", self.alpha)
        kw.setdefault("n_null", self.n_null)
        kw.setdefault("threshold_mode", self.threshold_mode)
        kw.setdefault("seed", self.seed)
        if self.confounder_cols is not None:
            kw.setdefault("confounder_cols", list(self.confounder_cols))
        if self.task in ("gaussian", "binary"):
            if self.backtrack:
                kw.setdefault("backtrack", True)
            if self.propose_representations:
                kw.setdefault("propose_representations", True)
            if self.soft_floor:
                kw.setdefault("soft_floor", True)
        if rule_bits is not None:
            kw["rule_bits"] = np.asarray(rule_bits, dtype=np.float64)
        if F_va is not None and y_va is not None:
            kw["F_va"] = F_va
            kw["y_va"] = y_va

        if self.task == "gaussian":
            res = ag.layer_cake_fit_gaussian(F_tr, y_tr, **kw)
        elif self.task == "binary":
            kw.setdefault("null_mode", self.null_mode)
            res = ag.layer_cake_fit_binary(F_tr, y_tr, **kw)
        else:
            kw.setdefault("null_mode", self.null_mode)
            res = ag.layer_cake_fit_multiclass(F_tr, y_tr, **kw)

        self.result_ = dict(res)
        # Normalize returned active feature indices, weights, and intercept across task variants
        active = list(res.get("active_ids", res.get("active", res.get("active_indices", []))))
        self.active_indices_ = [int(i) for i in active]
        self.confounder_ids_ = [int(i) for i in res.get("confounder_ids", [])]
        self.discovered_ids_ = [int(i) for i in res.get("discovered_ids", [i for i in self.active_indices_ if i not in set(self.confounder_ids_)])]
        self.proposed_features_ = list(res.get("proposed_features", []))
        self.bias_ = res.get("bias", res.get("intercept", 0.0))
        w = res.get("weights", res.get("w", None))
        if w is not None:
            self.weights_ = np.asarray(w, dtype=np.float64)
        else:
            # Fit clean readout on active subset if backend returned only active indices
            if self.active_indices_:
                A = F_tr[:, self.active_indices_]
                A_aug = np.concatenate([A, np.ones((len(F_tr), 1))], axis=1)
                coef, *_ = np.linalg.lstsq(A_aug, y_tr, rcond=None)
                self.weights_ = coef[:-1]
                self.bias_ = float(coef[-1])
            else:
                self.weights_ = np.zeros(0, dtype=np.float64)
                self.bias_ = float(np.mean(y_tr))

        rules = self.get_rules()
        dl = DescriptionLength(
            param_bits=float(len(self.active_indices_)),
            data_nll_bits=(
                float(res["val_nll_bits"])
                if "val_nll_bits" in res and res["val_nll_bits"] is not None
                else None
            ),
            notes=f"autoseed_graph.layer_cake({self.task})",
        )
        metrics = {
            "task": self.task,
            "n_active": len(self.active_indices_),
            "stop_reason": res.get("stop_reason"),
            "n_layers": len(res.get("layers", res.get("history", []))),
        }
        return AbstractionReport(
            method="LayerCakeAbstractor",
            mode=self.task,
            model=self,
            metrics=metrics,
            cost=CostReport(wall_seconds=time.perf_counter() - t0, n_params=len(self.active_indices_)),
            description_length=dl,
            rules=rules,
            provenance=Provenance(
                origin="san.autoseed.LayerCakeAbstractor",
                upstream_ref=f"autoseed_graph@{getattr(ag, '__version__', 'unknown')}",
                op="layer_cake_fit",
            ),
            backend_result=res,
        )

    def predict(self, X: Any, *, include_confounders: bool = True) -> Prediction:
        """Pure prediction (no state mutation, no label access).

        Delegates to the backend's ``predict`` / ``predict_logits`` callable when present
        (preserving nonlinear ``propose_representations=True`` / ``allow_interactions=True``
        features and ``include_confounders=True|False`` parity across autoseed_graph v0.1.8+).
        """
        if self.result_ is None:
            raise RuntimeError("LayerCakeAbstractor has not been fitted yet; call fit() first.")
        F = np.atleast_2d(np.asarray(X, dtype=np.float64))

        pred_fn = self.result_.get("predict") if self.task == "gaussian" else self.result_.get("predict_logits")
        if callable(pred_fn):
            try:
                logits = np.asarray(pred_fn(F, include_confounders=include_confounders), dtype=np.float64)
            except TypeError:
                logits = np.asarray(pred_fn(F), dtype=np.float64)
        elif not self.active_indices_ or self.weights_ is None or self.weights_.size == 0:
            if self.task == "multiclass":
                b = np.asarray(self.bias_, dtype=np.float64)
                logits = np.broadcast_to(b, (len(F), len(b))).copy()
            else:
                logits = np.full(len(F), float(self.bias_), dtype=np.float64)
        else:
            # IMPORTANT: `autoseed_graph.layer_cake_fit_*` returns `weights` ordered by
            # `active_ids` (discovery order, NOT column order!). Always check active-subset
            # alignment FIRST so full-active non-sorted `active_ids` (e.g. [1, 0]) never scramble columns!
            conf_set = set(self.confounder_ids_)
            if self.weights_.shape[0] == len(self.active_indices_):
                if include_confounders or not conf_set:
                    logits = F[:, self.active_indices_] @ self.weights_ + self.bias_
                else:
                    keep = [j for j, cid in enumerate(self.active_indices_) if cid not in conf_set]
                    if keep:
                        logits = F[:, [self.active_indices_[j] for j in keep]] @ self.weights_[keep] + self.bias_
                    elif self.task == "multiclass":
                        b = np.asarray(self.bias_, dtype=np.float64)
                        logits = np.broadcast_to(b, (len(F), len(b))).copy()
                    else:
                        logits = np.full(len(F), float(self.bias_), dtype=np.float64)
            elif self.weights_.shape[0] == F.shape[1]:
                logits = F @ self.weights_ + self.bias_
            else:
                raise ValueError(
                    f"Weight shape {self.weights_.shape} incompatible with n_active={len(self.active_indices_)} and n_features={F.shape[1]}"
                )

        if self.task == "binary":
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            return Prediction(mean=probs, probs=probs, metadata={"logits": logits})
        if self.task == "multiclass":
            mx = np.max(logits, axis=1, keepdims=True)
            ex = np.exp(logits - mx)
            probs = ex / np.sum(ex, axis=1, keepdims=True)
            return Prediction(mean=np.argmax(probs, axis=1).astype(np.float64), probs=probs, metadata={"logits": logits})
        return Prediction(mean=np.asarray(logits, dtype=np.float64))

    def get_rules(self) -> List[Rule]:
        rules: List[Rule] = []
        for pos, idx in enumerate(self.active_indices_):
            fname = self.feature_names_[idx] if idx < len(self.feature_names_) else f"f{idx}"
            w_val: Optional[float] = None
            if self.weights_ is not None and self.weights_.ndim == 1:
                if len(self.weights_) == len(self.active_indices_):
                    w_val = float(self.weights_[pos])
                elif idx < len(self.weights_):
                    w_val = float(self.weights_[idx])
            rules.append(
                Rule(
                    rule_id=f"layer_cake:{fname}",
                    kind="layer_cake_feature",
                    description=f"LayerCake {fname}" + (f" (w={w_val:+.3f})" if w_val is not None else ""),
                    spec={"feature_index": int(idx), "feature_name": fname},
                    polarity=(0 if w_val is None else (+1 if w_val >= 0 else -1)),
                    weight=w_val,
                    provenance=Provenance(origin="autoseed_graph.layer_cake", op="cmi_peel"),
                )
            )
        for p_idx, prop in enumerate(self.proposed_features_):
            kind = str(prop.get("kind", "proposed"))
            supp = list(prop.get("support", []))
            w_val = float(prop["weight"]) if "weight" in prop else None
            rules.append(
                Rule(
                    rule_id=f"layer_cake_rep:{kind}:{p_idx}",
                    kind=f"layer_cake_{kind}",
                    description=f"LayerCake {kind}({supp})" + (f" (w={w_val:+.3f})" if w_val is not None else ""),
                    spec=dict(prop),
                    polarity=(0 if w_val is None else (+1 if w_val >= 0 else -1)),
                    weight=w_val,
                    provenance=Provenance(origin="autoseed_graph.layer_cake", op="propose_representations"),
                )
            )
        return rules

    def description_length(self, data: Any = None) -> DescriptionLength:
        return DescriptionLength(param_bits=float(len(self.active_indices_)))


class AutoseedMotifProposer:
    """`san.core.FeatureProposer` wrapping `autoseed_graph.kmer_nd` 2D patches or
    `autoseed_graph.fastmotifs` labelled graph motifs so Autoseed Graph composes with
    ASA without modifying ASA internals."""

    def __init__(
        self,
        *,
        kind: str = "kmer_nd",  # "kmer_nd" | "graph"
        patch_shape: Tuple[int, int] = (2, 3),
        ks: Tuple[int, ...] = (3,),
        top_pos: int = 8,
        top_neg: int = 4,
        edge_label: str = "etype",
    ) -> None:
        if kind not in ("kmer_nd", "graph"):
            raise ValueError(f"Unknown kind={kind!r}; expected 'kmer_nd' or 'graph'")
        self.kind = kind
        self.patch_shape = tuple(patch_shape)
        self.ks = tuple(ks)
        self.top_pos = int(top_pos)
        self.top_neg = int(top_neg)
        self.edge_label = str(edge_label)

    def propose(
        self,
        data: Any,
        residuals: Optional[ResidualPacket] = None,
        current_rules: Sequence[Rule] = (),
    ) -> List[CandidateProposal]:
        # Verify autoseed_graph is available via clean lazy loader
        load_autoseed_graph()
        from adversarial_self_extraction.core.autoseed_graph_bridge import (
            mine_autoseed_graph_contrastive,
            mine_kmer_nd_2d_patches,
        )

        real_samples = data["real_samples"]
        gen_samples = data["gen_samples"]
        w_pos = None if residuals is None else residuals.sample_weights
        w_neg = None if residuals is None else residuals.neg_weights

        proposals: List[CandidateProposal] = []
        if self.kind == "kmer_nd":
            pos_list, neg_list = mine_kmer_nd_2d_patches(
                real_samples, gen_samples,
                w_pos=w_pos, w_neg=w_neg,
                patch_shape=self.patch_shape,
                top_pos=self.top_pos, top_neg=self.top_neg,
            )
            for idx_m, m in enumerate(pos_list + neg_list):
                pol = int(m.get("polarity", 1))
                patch_val = m.get("patch", m.get("patch_key", m.get("pattern", idx_m)))
                rid = f"autoseed_patch:{patch_val}"
                sc = float(abs(m.get("z", m.get("score", 0.0))))
                proposals.append(
                    CandidateProposal(
                        op="emerge" if pol >= 0 else "emerge_neg",
                        add_rules=[
                            Rule(
                                rule_id=rid,
                                kind="autoseed_kmer_nd",
                                description=str(m.get("description", f"{rid} (z={sc:.2f})")),
                                spec=dict(m),
                                polarity=pol,
                                provenance=Provenance(origin="autoseed_graph.kmer_nd", op="local_maxima"),
                            )
                        ],
                        score=sc,
                        reason="autoseed_graph kmer_nd local maximum",
                    )
                )
            return proposals

        pos_g, neg_g = mine_autoseed_graph_contrastive(
            real_samples, gen_samples,
            w_pos=w_pos, w_neg=w_neg,
            ks=self.ks, edge_label=self.edge_label,
        )
        for idx_g, m in enumerate(pos_g + neg_g):
            pol = int(m.get("polarity", 1))
            key_id = m.get("key_repr", m.get("description", idx_g))
            rid = f"autoseed_graph:{key_id}"
            sc = float(abs(m.get("z", m.get("score", 0.0))))
            proposals.append(
                CandidateProposal(
                    op="emerge" if pol >= 0 else "emerge_neg",
                    add_rules=[
                        Rule(
                            rule_id=rid,
                            kind="autoseed_graph_motif",
                            description=str(m.get("description", rid)),
                            spec=dict(m),
                            polarity=pol,
                            provenance=Provenance(origin="autoseed_graph.fastmotifs", op="local_maxima"),
                        )
                    ],
                    score=sc,
                    reason="autoseed_graph fastmotifs local maximum",
                )
            )
        return proposals


__all__ = [
    "AutoseedMotifProposer",
    "LayerCakeAbstractor",
    "is_autoseed_graph_available",
    "load_autoseed_graph",
]
