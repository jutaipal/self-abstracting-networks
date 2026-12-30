"""Dynamic & Reversible Inference-Time Self-Abstraction (`san.itsa.dynamic`).

Wraps `inference_self_abstraction.dynamic_reversible_itsa.DynamicReversibleITSA`
(upstream specialist branch `inference-time-self-abstraction@c78a22a1`, 87 Lean 4 theorems)
so it can wrap **ANY** `san.core.Predictor` or callable `f(X) -> y` (ASA, Autoseed Layer-Cake,
PyTorch neural nets, or novel future learners) while strictly enforcing causal separation:
  1. `predict_one(x)` — pure, zero state mutation, returns `Prediction` + `UncertaintyEstimate`.
  2. `observe(x, y)`  — records realized outcome strictly after prediction.
  3. `revise()`       — applies/flushes reversible structural revisions & returns `RevisionRecord`s.
  4. `start_episode()`— consolidates active mechanisms to DORMANT (zero obsolete-assumption harm).
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.core.protocols import Predictor
from san.core.types import (
    DescriptionLength,
    Prediction,
    Provenance,
    RevisionHistory,
    RevisionRecord,
    Rule,
    UncertaintyEstimate,
    coerce_prediction,
)


def _as_batch_predict_fn(base_predictor: Any) -> Callable[[np.ndarray], np.ndarray]:
    """Adapt any `san.core.Predictor` or plain callable `f(X) -> y` into a 1D NumPy batch fn."""
    if isinstance(base_predictor, Predictor):
        def _fn(X: np.ndarray) -> np.ndarray:
            p = coerce_prediction(base_predictor.predict(X))
            return np.asarray(p.mean, dtype=np.float64).ravel()
        return _fn
    if callable(base_predictor):
        def _fn(X: np.ndarray) -> np.ndarray:
            p = coerce_prediction(base_predictor(X))
            return np.asarray(p.mean, dtype=np.float64).ravel()
        return _fn
    raise TypeError(
        f"base_predictor must implement `san.core.Predictor` or be callable, got {type(base_predictor).__name__}"
    )


class DynamicReversibleITSA:
    """Architecture-agnostic Dynamic & Reversible Inference-Time Self-Abstractor.

    Implements `OnlineLearner`, `Predictor` (pure batch prediction over current episode state),
    `HasRules`, and `Reversible` (`checkpoint` / `rollback`).
    """

    def __init__(
        self,
        base_predictor: Any,
        *,
        base_sigma: float = 0.5,
        n_features: int,
        anchor_indices: Sequence[int] = (0, 1, 2, 3),
        tau_rev_bits: float = 8.0,
        cusum_drift_bits: float = 0.25,
        tau_dorm_revival_bits: float = 6.5,
        sel_bits: float = 9.0,
        min_support: int = 10,
        check_interval: int = 10,
        window_size: int = 160,
        enable_version_space: bool = True,
        enable_representation_invention: bool = True,
        enable_regime_offset: bool = True,
        auto_revise_on_observe: bool = True,
        seed: int = 42,
    ) -> None:
        from inference_self_abstraction.dynamic_reversible_itsa import (
            DynamicReversibleITSA as _UpstreamDynamicITSA,
        )

        self.base_predictor = base_predictor
        self._base_fn = _as_batch_predict_fn(base_predictor)
        self.auto_revise_on_observe = bool(auto_revise_on_observe)
        self._engine = _UpstreamDynamicITSA(
            base_predict_fn=self._base_fn,
            base_sigma=float(base_sigma),
            n_features=int(n_features),
            anchor_indices=tuple(anchor_indices),
            tau_rev_bits=float(tau_rev_bits),
            cusum_drift_bits=float(cusum_drift_bits),
            tau_dorm_revival_bits=float(tau_dorm_revival_bits),
            sel_bits=float(sel_bits),
            min_support=int(min_support),
            check_interval=int(check_interval),
            window_size=int(window_size),
            enable_version_space=bool(enable_version_space),
            enable_representation_invention=bool(enable_representation_invention),
            enable_regime_offset=bool(enable_regime_offset),
            seed=int(seed),
        )
        self._pending_obs: List[Tuple[np.ndarray, float]] = []
        self._seen_events: int = 0
        self.revision_history = RevisionHistory()

    @property
    def engine(self) -> Any:
        """Direct escape-hatch access to the underlying specialist ITSA engine."""
        return self._engine

    def start_episode(self) -> None:
        """Consolidate episode mechanisms into DORMANT library with zero active stale state."""
        self._pending_obs.clear()
        self._engine.start_new_episode()

    def predict_one(self, x: Any) -> Prediction:
        """Strictly causal single-step prediction BEFORE seeing `y_t` (zero state mutation)."""
        x_arr = np.asarray(x, dtype=np.float64)
        mu, sigma, info = self._engine.predict_one(x_arr)
        vs_var = float(info.get("vs_disagreement_var", 0.0))
        aleat_var = float(self._engine.base_sigma ** 2)
        tot_var = float(sigma ** 2)
        param_var = max(0.0, tot_var - aleat_var - vs_var)
        return Prediction(
            mean=np.asarray([mu], dtype=np.float64),
            uncertainty=UncertaintyEstimate(
                total_std=np.asarray([sigma], dtype=np.float64),
                aleatoric_var=np.asarray([aleat_var], dtype=np.float64),
                parameter_var=np.asarray([param_var], dtype=np.float64),
                structural_var=np.asarray([vs_var], dtype=np.float64),
            ),
            metadata=dict(info),
        )

    def predict(self, X: Any) -> Prediction:
        """Pure batch prediction over current episode state (zero state mutation)."""
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        means = np.zeros(len(X2), dtype=np.float64)
        stds = np.zeros(len(X2), dtype=np.float64)
        vs_vars = np.zeros(len(X2), dtype=np.float64)
        for i in range(len(X2)):
            mu, sigma, info = self._engine.predict_one(X2[i])
            means[i] = mu
            stds[i] = sigma
            vs_vars[i] = float(info.get("vs_disagreement_var", 0.0))
        return Prediction(
            mean=means,
            uncertainty=UncertaintyEstimate(
                total_std=stds,
                aleatoric_var=np.full(len(X2), float(self._engine.base_sigma ** 2), dtype=np.float64),
                structural_var=vs_vars,
            ),
        )

    def observe(self, x: Any, y: Any) -> Dict[str, Any]:
        """Record realized `(x_t, y_t)` strictly post-prediction."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_val = float(np.asarray(y).ravel()[0])
        if self.auto_revise_on_observe:
            self._engine.observe_and_revise(x_arr, y_val)
            new_recs = self._collect_new_revisions()
            return {"step": self._engine.t_ep, "n_new_revisions": len(new_recs)}
        self._pending_obs.append((x_arr, y_val))
        return {"step": self._engine.t_ep + len(self._pending_obs), "buffered": len(self._pending_obs)}

    def revise(self) -> List[RevisionRecord]:
        """Apply any buffered observations and return newly created `RevisionRecord`s."""
        if self._pending_obs:
            for x_arr, y_val in self._pending_obs:
                self._engine.observe_and_revise(x_arr, y_val)
            self._pending_obs.clear()
        return self._collect_new_revisions()

    def _collect_new_revisions(self) -> List[RevisionRecord]:
        ev_list = self._engine.events[self._seen_events :]
        self._seen_events = len(self._engine.events)
        recs: List[RevisionRecord] = []
        for ev in ev_list:
            op = str(ev.get("op", "itsa_event"))
            name = str(ev.get("name", ""))
            removed = (name,) if op == "suspend_to_dormant" and name else ()
            added = (name,) if op != "suspend_to_dormant" and name else ()
            rec = RevisionRecord(
                step=int(ev.get("t", self._engine.t_ep)),
                op=op,
                accepted=True,
                added_ids=added,
                removed_ids=removed,
                gate_name="reverse_cusum_or_kraft",
                reason=op,
                extra={k: v for k, v in ev.items() if k not in ("t", "op", "name")},
            )
            self.revision_history.append(rec)
            recs.append(rec)
        return recs

    def get_rules(self) -> List[Rule]:
        """Expose active and dormant mechanisms as `san.core.Rule` objects."""
        out: List[Rule] = []
        for m in self._engine.active_mechs:
            out.append(
                Rule(
                    rule_id=f"itsa:{m.name}",
                    kind=m.kind,
                    description=f"ACTIVE {m.name} (w={m.weight:+.3f})",
                    spec={"indices": list(m.indices)},
                    polarity=+1 if m.weight >= 0 else -1,
                    weight=float(m.weight),
                    description_length=DescriptionLength(struct_bits=float(m.code_bits)),
                    provenance=Provenance(origin="san.itsa.DynamicReversibleITSA", lifecycle_state="active", op="promote"),
                )
            )
        active_keys = {m.key() for m in self._engine.active_mechs}
        for k, dm in self._engine.dormant_library.items():
            if k in active_keys:
                continue
            out.append(
                Rule(
                    rule_id=f"itsa_dormant:{dm.name}",
                    kind=dm.kind,
                    description=f"DORMANT {dm.name} (w={dm.weight:+.3f})",
                    spec={"indices": list(dm.indices)},
                    polarity=+1 if dm.weight >= 0 else -1,
                    weight=float(dm.weight),
                    description_length=DescriptionLength(struct_bits=float(dm.code_bits)),
                    provenance=Provenance(origin="san.itsa.DynamicReversibleITSA", lifecycle_state="dormant", op="suspend"),
                )
            )
        return out

    def checkpoint(self) -> Any:
        """Snapshot mutable ITSA state (active/dormant/version-space/CUSUM buffers) for rollback."""
        return (
            copy.deepcopy(self._engine.active_mechs),
            copy.deepcopy(self._engine.dormant_library),
            copy.deepcopy(self._engine.version_spaces),
            list(self._engine.win_X),
            list(self._engine.win_y),
            list(self._engine.win_base),
            int(self._engine.t_ep),
            float(self._engine.blindness_cusum),
            int(self._engine.last_invention_t),
            list(self._engine.events),
            int(self._seen_events),
        )

    def rollback(self, snapshot: Any) -> None:
        (
            act, dorm, vs, wx, wy, wb, t_ep, b_cusum, last_inv, evs, seen
        ) = snapshot
        self._engine.active_mechs = copy.deepcopy(act)
        self._engine.dormant_library = copy.deepcopy(dorm)
        self._engine.version_spaces = copy.deepcopy(vs)
        self._engine.win_X = list(wx)
        self._engine.win_y = list(wy)
        self._engine.win_base = list(wb)
        self._engine.t_ep = int(t_ep)
        self._engine.blindness_cusum = float(b_cusum)
        self._engine.last_invention_t = int(last_inv)
        self._engine.events = list(evs)
        self._seen_events = int(seen)
        self._pending_obs.clear()


__all__ = ["DynamicReversibleITSA"]
