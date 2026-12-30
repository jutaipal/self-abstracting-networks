"""Joint Adversarial Self-Abstractor (`san.asa.joint`) — Architectural Contract & Scaffolds.

Separates engineering consolidation from scientific innovation:
  - **Shared-model Joint ASA (`shared_model: JointModel`)**: provides the explicit, minimal
    contract where BOTH a generative adversary (`P_M(X)` vs. real `X`) and a predictive
    adversary (`P_M(Y | X)` vs. `Y` / `f_AI(X)`) propose edits into ONE common `JointModel`
    gated by a reversible joint objective:
        `J(M) = L(M) + L(D_X | M) + lambda_pred * L(D_{Y|X} | M)`.
    Full algorithmic optimization and empirical benchmarking of Joint ASA is tracked as a
    distinct research track (see `ARCHITECTURE.md` §Joint ASA Research Track).
  - **Legacy Hybrid Fallback (`mode="hybrid_sequential"`)**: when separate generative and
    predictive adapters are supplied without a shared `JointModel`, preserves existing
    sequential `mode="hybrid"` reproducibility explicitly without claiming shared-model coupling.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np

from san.core.protocols import FeatureProposer, JointModel
from san.core.types import (
    AbstractionReport,
    CostReport,
    DescriptionLength,
    Prediction,
    Provenance,
    ResidualPacket,
    RevisionHistory,
    RevisionRecord,
    Rule,
    coerce_prediction,
)
from san.guards.kraft import kraft_selection_bits


@dataclass
class JointASAConfig:
    """Configuration for the reversible Joint ASA contract."""
    lambda_pred: float = 1.0
    max_rounds: int = 4
    gate_mode: str = "kraft"   # "fixed" | "kraft"
    selection_margin_bits: float = 0.5
    kraft_alpha: float = 0.05
    seed: int = 42


def _predictive_nll_bits(y: np.ndarray, pred: np.ndarray) -> float:
    """Exact Gaussian profile NLL or binary Bernoulli NLL in total bits.

    For binary `{0, 1}` targets, `pred` MUST lie in `[0, 1]` (probabilities); values outside
    `[0, 1]` raise `ValueError` to prevent silent logit-vs-probability confusion.
    """
    y_a = np.asarray(y, dtype=np.float64).ravel()
    p_a = np.asarray(pred, dtype=np.float64).ravel()
    uniq = np.unique(y_a)
    if len(uniq) <= 2 and all(float(u) in (0.0, 1.0) for u in uniq):
        if float(np.min(p_a)) < -1e-6 or float(np.max(p_a)) > 1.0 + 1e-6:
            raise ValueError(
                "Binary JointASA predictions must be probabilities in [0, 1] (got values outside [0, 1])."
            )
        p_clip = np.clip(p_a, 1e-6, 1.0 - 1e-6)
        return float(-np.sum(y_a * np.log2(p_clip) + (1.0 - y_a) * np.log2(1.0 - p_clip)))
    mse = max(float(np.mean((y_a - p_a) ** 2)), 1e-12)
    return float(0.5 * len(y_a) * math.log2(2.0 * math.pi * math.e * mse))


class JointASA:
    """Joint Adversarial Self-Abstractor supporting a shared `JointModel` contract AND
    explicitly preserving legacy sequential `hybrid` execution when no shared model is given.
    """

    def __init__(
        self,
        shared_model: Optional[JointModel] = None,
        *,
        generative_proposers: Sequence[FeatureProposer] = (),
        predictive_proposers: Sequence[FeatureProposer] = (),
        config: Optional[JointASAConfig] = None,
    ) -> None:
        self.shared_model = shared_model
        self.generative_proposers = list(generative_proposers)
        self.predictive_proposers = list(predictive_proposers)
        self.config = config or JointASAConfig()
        self.model_: Optional[JointModel] = None
        self.revision_history_: RevisionHistory = RevisionHistory()

    def _joint_objective_bits(
        self,
        model: JointModel,
        X_val: Any,
        y_val: Any,
    ) -> Dict[str, float]:
        gen_nll = float(np.sum(model.log_prob_bits(X_val)))
        pred_mean = coerce_prediction(model.predict(X_val)).mean
        pred_nll = _predictive_nll_bits(np.asarray(y_val, dtype=np.float64), pred_mean)
        if hasattr(model, "description_length"):
            dl = model.description_length(None)
            m_bits = float(dl.model_bits or 0.0)
        elif hasattr(model, "model_bits"):
            m_bits = float(model.model_bits())
        else:
            m_bits = 0.0
        total = m_bits + gen_nll + self.config.lambda_pred * pred_nll
        return {
            "model_bits": m_bits,
            "gen_val_nll_bits": gen_nll,
            "pred_val_nll_bits": pred_nll,
            "joint_mdl_bits": total,
        }

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        *,
        teacher: Optional[Callable] = None,
    ) -> AbstractionReport:
        """Fit a shared `JointModel` by alternating generative and predictive proposals
        under one common reversible Two-Part MDL + Kraft gate."""
        if self.shared_model is None:
            raise ValueError(
                "JointASA.fit() requires a `shared_model` implementing `san.core.JointModel`. "
                "For legacy disjoint generative + predictive runs, call `JointASA.run_hybrid_sequential(...)`."
            )
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.config.seed)
        cur_rules: List[Rule] = list(self.shared_model.get_rules()) if hasattr(self.shared_model, "get_rules") else []
        model = self.shared_model.fit_joint(X_train, y_train, rules=cur_rules, rng=rng)
        cur_obj = self._joint_objective_bits(model, X_val, y_val)
        rev_hist = RevisionHistory()

        for rnd in range(1, self.config.max_rounds + 1):
            gen_samples = model.sample(len(X_train), rng)
            pred_tr = coerce_prediction(model.predict(X_train)).mean
            y_tr_np = np.asarray(y_train, dtype=np.float64).ravel()
            resid_pred = y_tr_np - pred_tr.ravel()
            if teacher is not None:
                t_pred = coerce_prediction(teacher(X_train)).mean.ravel()
                adv_diff = (y_tr_np - pred_tr.ravel()) ** 2 - (y_tr_np - t_pred) ** 2
                w_adv = np.maximum(0.0, adv_diff) + 1e-3
            else:
                w_adv = np.abs(resid_pred)

            gen_pkt = ResidualPacket(kind="generative", metadata={"round": rnd})
            pred_pkt = ResidualPacket(
                kind="predictive",
                values=resid_pred,
                sample_weights=w_adv,
                metadata={"round": rnd},
            )

            proposals = []
            for p in self.generative_proposers:
                proposals.extend(
                    p.propose({"real_samples": X_train, "gen_samples": gen_samples}, gen_pkt, cur_rules)
                )
            for p in self.predictive_proposers:
                proposals.extend(
                    p.propose({"X_train": X_train, "y_train": y_train}, pred_pkt, cur_rules)
                )
            if not proposals:
                break

            margin = (
                max(
                    self.config.selection_margin_bits,
                    kraft_selection_bits(len(proposals), rnd, alpha=self.config.kraft_alpha),
                )
                if self.config.gate_mode == "kraft"
                else float(self.config.selection_margin_bits)
            )

            best_tuple = None
            for cp in proposals:
                rm = set(cp.remove_rule_ids)
                trial_rules = [r for r in cur_rules if r.rule_id not in rm]
                existing = {r.rule_id for r in trial_rules}
                for r in cp.add_rules:
                    if r.rule_id not in existing:
                        trial_rules.append(r)
                        existing.add(r.rule_id)
                cand_model = copy.deepcopy(model).fit_joint(X_train, y_train, rules=trial_rules, rng=rng)
                cand_obj = self._joint_objective_bits(cand_model, X_val, y_val)
                delta = cand_obj["joint_mdl_bits"] - cur_obj["joint_mdl_bits"]
                if best_tuple is None or delta < best_tuple[0]:
                    best_tuple = (delta, cp, trial_rules, cand_model, cand_obj)

            assert best_tuple is not None
            delta, cp, trial_rules, cand_model, cand_obj = best_tuple
            accepted = bool(delta < -margin)
            rev_hist.append(
                RevisionRecord(
                    step=rnd,
                    op=cp.op,
                    accepted=accepted,
                    added_ids=tuple(r.rule_id for r in cp.add_rules),
                    removed_ids=tuple(cp.remove_rule_ids),
                    delta_mdl_bits=float(delta),
                    gate_name=f"joint_{self.config.gate_mode}",
                    reason=cp.reason,
                )
            )
            if accepted:
                model = cand_model
                cur_rules = trial_rules
                cur_obj = cand_obj
            else:
                break

        self.model_ = model
        self.revision_history_ = rev_hist
        dl = DescriptionLength(
            struct_bits=cur_obj["model_bits"],
            data_nll_bits=cur_obj["gen_val_nll_bits"] + self.config.lambda_pred * cur_obj["pred_val_nll_bits"],
            notes=f"joint_lambda_pred={self.config.lambda_pred}",
        )
        return AbstractionReport(
            method="JointASA",
            mode="joint",
            model=self,
            metrics=cur_obj,
            cost=CostReport(wall_seconds=time.perf_counter() - t0, n_params=len(cur_rules)),
            description_length=dl,
            rules=list(cur_rules),
            revision_history=rev_hist,
            provenance=Provenance(origin="san.asa.JointASA", op="fit_joint"),
            backend_result=model,
        )

    @staticmethod
    def run_hybrid_sequential(**kwargs: Any) -> Any:
        """Explicit legacy sequential `mode='hybrid'` wrapper (preserves existing behavior)."""
        from self_abstractor_api import run_self_abstractor
        return run_self_abstractor(mode="hybrid", **kwargs)

    def predict(self, X: Any) -> Prediction:
        if self.model_ is None:
            raise RuntimeError("JointASA has not been fitted yet.")
        return coerce_prediction(self.model_.predict(X))

    def sample(self, n: int, rng: np.random.Generator) -> Sequence[Any]:
        if self.model_ is None:
            raise RuntimeError("JointASA has not been fitted yet.")
        return self.model_.sample(n, rng)

    def log_prob_bits(self, samples: Sequence[Any]) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("JointASA has not been fitted yet.")
        return self.model_.log_prob_bits(samples)

    def get_rules(self) -> List[Rule]:
        if self.model_ is None:
            return []
        return list(self.model_.get_rules()) if hasattr(self.model_, "get_rules") else []

    def description_length(self, data: Any = None) -> DescriptionLength:
        if self.model_ is None:
            return DescriptionLength()
        if hasattr(self.model_, "description_length"):
            return self.model_.description_length(data)
        return DescriptionLength()

    def checkpoint(self) -> Any:
        return (copy.deepcopy(self.model_), list(self.revision_history_.records))

    def rollback(self, snapshot: Any) -> None:
        m, hist = snapshot
        self.model_ = copy.deepcopy(m)
        self.revision_history_ = RevisionHistory(records=list(hist))


__all__ = ["JointASA", "JointASAConfig"]
