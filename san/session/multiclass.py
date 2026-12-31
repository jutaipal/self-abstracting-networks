"""Native Label-Permutation-Invariant Multiclass SAN (`san.session.multiclass`, BUG-016 fix).

Wraps `K >= 2` independent Law-2 Kraft-gated binary `SANSession` classifiers in a clean
One-vs-Rest (OvR) ensemble so multiclass targets (arbitrary integers or string class labels)
are NEVER treated as ordered continuous regression values, remain 100% invariant to class
renumbering, and inherit compact/imbalanced rare-class Kraft confirmation (`BUG-010`/`BUG-014`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from .engine import SANSession
from .types import SessionBudget
from san.core.types import DescriptionLength, Prediction, Rule


class MulticlassSAN:
    """One-vs-Rest Kraft-gated multiclass classifier built from per-class binary `SANSession`s."""

    def __init__(
        self,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        *,
        strategy: Optional[Dict[str, Any]] = None,
        budget: Optional[SessionBudget] = None,
        feature_names: Optional[Sequence[str]] = None,
        feature_units: Optional[Sequence[Optional[str]]] = None,
        kraft_alpha: float = 0.05,
        val_confirm_frac: float = 0.35,
        seed: int = 42,
    ) -> None:
        self.X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        self.y_train_raw = np.asarray(y_train).ravel()
        self.X_val = np.atleast_2d(np.asarray(X_val, dtype=np.float64))
        self.y_val_raw = np.asarray(y_val).ravel()
        if len(self.X_train) != len(self.y_train_raw) or len(self.X_val) != len(self.y_val_raw):
            raise ValueError("X and y lengths must match")
        self.classes_: np.ndarray = np.unique(np.concatenate([self.y_train_raw, self.y_val_raw]))
        if len(self.classes_) < 2:
            raise ValueError(f"MulticlassSAN requires at least 2 distinct classes, got {len(self.classes_)}")

        self.seed = int(seed)
        self.sessions_: Dict[Any, SANSession] = {}
        # Bonferroni-tightened per-class alpha or nominal per-class alpha (strictly Kraft-gated!)
        for k_idx, cls in enumerate(self.classes_):
            y_tr_k = (self.y_train_raw == cls).astype(np.float64)
            y_va_k = (self.y_val_raw == cls).astype(np.float64)
            # Use deterministic class-invariant seed offset so relabeling classes gives identical fits!
            # (Wait: for true label-order invariance, every class session starts from the same base seed!)
            self.sessions_[cls] = SANSession(
                self.X_train,
                y_tr_k,
                self.X_val,
                y_va_k,
                strategy=dict(strategy) if strategy else None,
                budget=budget,
                feature_names=feature_names,
                feature_units=feature_units,
                kraft_alpha=kraft_alpha,
                val_confirm_frac=val_confirm_frac,
                seed=self.seed,
            )

    def run(self, max_rounds: Optional[int] = None) -> "MulticlassSAN":
        for cls in self.classes_:
            self.sessions_[cls].run(max_rounds=max_rounds)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        raw = np.column_stack([self.sessions_[cls].predict(X2).mean for cls in self.classes_])
        raw = np.clip(raw, 1e-6, 1.0 - 1e-6)
        denom = np.sum(raw, axis=1, keepdims=True)
        return raw / np.maximum(denom, 1e-12)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_structured(self, X: Any) -> Prediction:
        """Return a `san.core.Prediction` carrying class labels (`mean`) and class probabilities (`probs`)."""
        probs = self.predict_proba(X)
        labels = self.classes_[np.argmax(probs, axis=1)]
        return Prediction(mean=labels, probs=probs, metadata={"classes": self.classes_.tolist()})

    def get_rules(self) -> List[Rule]:
        """Return all accepted symbolic rules across all One-vs-Rest class sessions (`san.core.HasRules`)."""
        rules: List[Rule] = []
        for cls in self.classes_:
            for r in self.sessions_[cls].get_rules():
                rules.append(
                    Rule(
                        rule_id=f"class_{cls}__{r.rule_id}",
                        kind=r.kind,
                        description=f"[class={cls}] {r.description}",
                        spec={**dict(r.spec), "class_label": cls.item() if hasattr(cls, "item") else cls},
                        polarity=r.polarity,
                        weight=r.weight,
                        description_length=r.description_length,
                        provenance=r.provenance,
                    )
                )
        return rules

    def description_length(self, data: Any = None) -> DescriptionLength:
        """Total Two-Part MDL across all per-class binary sessions (`san.core.HasDescriptionLength`)."""
        sb = sum(self.sessions_[c].description_length().struct_bits for c in self.classes_)
        pb = sum(self.sessions_[c].description_length().param_bits for c in self.classes_)
        nll = None
        if data is not None and isinstance(data, tuple) and len(data) == 2:
            Xd, yd = data
            ev = self.evaluate_test(Xd, yd)
            nll = float(ev["cross_entropy_bits"]) * max(len(np.asarray(yd).ravel()), 1)
        return DescriptionLength(struct_bits=float(sb), param_bits=float(pb), data_nll_bits=nll)

    def rules_per_class(self) -> Dict[Any, List[str]]:
        return {cls: [sp.feature_id for sp in self.sessions_[cls].active_features] for cls in self.classes_}

    def evaluate_test(self, X_test: Any, y_test: Any) -> Dict[str, Any]:
        y_true = np.asarray(y_test).ravel()
        probs = self.predict_proba(X_test)
        y_pred = self.classes_[np.argmax(probs, axis=1)]
        acc = float(np.mean(y_pred == y_true))
        # Exact multiclass cross-entropy in bits
        cls_to_i = {c: i for i, c in enumerate(self.classes_)}
        nll_bits = 0.0
        for row_i, yt in enumerate(y_true):
            idx = cls_to_i.get(yt, None)
            p_true = float(probs[row_i, idx]) if idx is not None else 1e-6
            nll_bits -= float(np.log2(max(p_true, 1e-6)))
        # Macro F1
        f1s = []
        for cls in self.classes_:
            tp = float(np.sum((y_pred == cls) & (y_true == cls)))
            fp = float(np.sum((y_pred == cls) & (y_true != cls)))
            fn = float(np.sum((y_pred != cls) & (y_true == cls)))
            f1s.append((2.0 * tp) / max(2.0 * tp + fp + fn, 1e-12))
        return {
            "accuracy": round(acc, 5),
            "macro_f1": round(float(np.mean(f1s)), 5),
            "cross_entropy_bits": round(nll_bits / max(len(y_true), 1), 5),
            "total_rules": int(sum(len(self.sessions_[c].active_features) for c in self.classes_)),
            "rules_per_class": [len(self.sessions_[c].active_features) for c in self.classes_],
        }


__all__ = ["MulticlassSAN"]
