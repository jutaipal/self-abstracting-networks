"""Hierarchical Tri-Permission Reversible Inference-Time Self-Abstraction (`san.itsa.hierarchical`).

Wraps `inference_self_abstraction.hierarchical_tri_permission_itsa.HierarchicalTriPermissionITSA`
(upstream specialist branch `inference-time-self-abstraction@e1d3d0d`, 101 Lean 4 theorems)
as an opt-in specialist peer to `DynamicReversibleITSA`, accepting **ANY** `san.core.Predictor`
or callable `f(X) -> y` under strict causal separation:
  1. `predict_one(x)` — pure, zero state mutation, uses ONLY `PREDICT`-permitted mechanisms.
  2. `observe(x, y)`  — records realized outcome strictly after prediction.
  3. `revise()`       — applies/flushes reversible structural revisions & returns `RevisionRecord`s.
  4. `start_episode()`— safely downgrades `PREDICT` mechanisms to `RETAIN` in `HierarchicalDormantTree`.

Honest empirical boundaries (from `HIERARCHICAL_TRI_PERMISSION_REPORT.md`):
  - Under Simpson's parent–child cancellation (Ep7), flat `DynamicReversibleITSA` can beat
    hierarchical routing; keep `DynamicReversibleITSA` as the flat peer for comparison.
  - Active Version-Space EIG (`select_next_query_eig`) wins low budgets (`B=500`), whereas at
    high budgets (`B >= 1500`) random sampling can match or beat heuristic confirmation.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.core.types import (
    DescriptionLength,
    Prediction,
    Provenance,
    RevisionHistory,
    RevisionRecord,
    Rule,
    UncertaintyEstimate,
)
from san.itsa.dynamic import _as_batch_predict_fn


class HierarchicalTriPermissionITSA:
    """Architecture-agnostic Hierarchical Tri-Permission Reversible ITSA.

    Implements `OnlineLearner`, `Predictor` (pure batch prediction over `PREDICT`-permitted
    mechanisms), `HasRules`, and `Reversible` (`checkpoint` / `rollback`).
    """

    def __init__(
        self,
        base_predictor: Any,
        *,
        base_sigma: float = 0.5,
        n_features: int,
        corr_groups: Optional[Sequence[Any]] = None,
        tau_inv_bits: float = 3.0,
        tau_ret_bits: float = 7.0,
        tau_pred_bits: float = 12.0,
        tau_rev_bits: float = 8.0,
        staged_confirmation: bool = True,
        min_confirm_hits: int = 12,
        tau_confirm_bits: float = 10.0,
        hierarchical_routing: bool = True,
        kalman_q: float = 0.015,
        enable_kalman_drift: bool = True,
        enable_invention: bool = True,
        window_size: int = 160,
        check_interval: int = 10,
        auto_revise_on_observe: bool = True,
        seed: int = 42,
    ) -> None:
        from inference_self_abstraction.hierarchical_tri_permission_itsa import (
            HierarchicalTriPermissionITSA as _UpstreamHierarchicalITSA,
        )

        self.base_predictor = base_predictor
        self._base_fn = _as_batch_predict_fn(base_predictor)
        self.auto_revise_on_observe = bool(auto_revise_on_observe)
        self._engine = _UpstreamHierarchicalITSA(
            base_predict_fn=self._base_fn,
            base_sigma=float(base_sigma),
            n_features=int(n_features),
            corr_groups=list(corr_groups) if corr_groups is not None else None,
            tau_inv_bits=float(tau_inv_bits),
            tau_ret_bits=float(tau_ret_bits),
            tau_pred_bits=float(tau_pred_bits),
            tau_rev_bits=float(tau_rev_bits),
            staged_confirmation=bool(staged_confirmation),
            min_confirm_hits=int(min_confirm_hits),
            tau_confirm_bits=float(tau_confirm_bits),
            hierarchical_routing=bool(hierarchical_routing),
            kalman_q=float(kalman_q),
            enable_kalman_drift=bool(enable_kalman_drift),
            enable_invention=bool(enable_invention),
            window_size=int(window_size),
            check_interval=int(check_interval),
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
        """Safely downgrade active `PREDICT` mechanisms to `RETAIN` inside `HierarchicalDormantTree`."""
        self._pending_obs.clear()
        self._engine.start_new_episode()

    def predict_one(self, x: Any) -> Prediction:
        """Strictly causal single-step prediction BEFORE seeing `y_t` (zero state mutation)."""
        x_arr = np.asarray(x, dtype=np.float64)
        mu, sigma, info = self._engine.predict_one(x_arr)
        aleat_var = float(self._engine.base_sigma ** 2)
        param_var = max(0.0, float(sigma ** 2) - aleat_var)
        return Prediction(
            mean=np.asarray([mu], dtype=np.float64),
            uncertainty=UncertaintyEstimate(
                total_std=np.asarray([sigma], dtype=np.float64),
                aleatoric_var=np.asarray([aleat_var], dtype=np.float64),
                parameter_var=np.asarray([param_var], dtype=np.float64),
            ),
            metadata=dict(info),
        )

    def predict(self, X: Any) -> Prediction:
        """Pure batch prediction over current `PREDICT`-permitted mechanisms (zero state mutation)."""
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        means = np.zeros(len(X2), dtype=np.float64)
        stds = np.zeros(len(X2), dtype=np.float64)
        param_vars = np.zeros(len(X2), dtype=np.float64)
        aleat_var = float(self._engine.base_sigma ** 2)
        for i in range(len(X2)):
            mu, sigma, _ = self._engine.predict_one(X2[i])
            means[i] = mu
            stds[i] = sigma
            param_vars[i] = max(0.0, float(sigma ** 2) - aleat_var)
        return Prediction(
            mean=means,
            uncertainty=UncertaintyEstimate(
                total_std=stds,
                aleatoric_var=np.full(len(X2), aleat_var, dtype=np.float64),
                parameter_var=param_vars,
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
            op = str(ev.get("op", "hierarchical_itsa_event"))
            mid = str(ev.get("id", ev.get("name", "")))
            removed = (mid,) if "demote" in op and mid else ()
            added = (mid,) if "demote" not in op and mid else ()
            rec = RevisionRecord(
                step=int(ev.get("t", self._engine.t_ep)),
                op=op,
                accepted=True,
                added_ids=added,
                removed_ids=removed,
                gate_name="tri_permission_cusum_kalman",
                reason=op,
                extra={k: v for k, v in ev.items() if k not in ("t", "op", "id", "name")},
            )
            self.revision_history.append(rec)
            recs.append(rec)
        return recs

    def get_rules(self) -> List[Rule]:
        """Expose `PREDICT`-active and `RETAIN`-dormant hierarchical mechanisms as `san.core.Rule`s."""
        out: List[Rule] = []
        active_ids = set(self._engine.predict_mechs.keys())
        for mid, m in self._engine.predict_mechs.items():
            out.append(
                Rule(
                    rule_id=f"hitsa:{mid}",
                    kind=m.kind,
                    description=f"PREDICT {mid} (family={m.family_id}, w={m.weight:+.3f})",
                    spec={"indices": list(m.indices), "family_id": m.family_id, "is_parent": bool(m.is_parent)},
                    polarity=+1 if m.weight >= 0 else -1,
                    weight=float(m.weight),
                    description_length=DescriptionLength(struct_bits=float(m.stored_bits)),
                    provenance=Provenance(
                        origin="san.itsa.HierarchicalTriPermissionITSA",
                        lifecycle_state="active",
                        op="predict_permission",
                    ),
                )
            )
        for dm in self._engine.dormant_tree.all_retained_flat():
            if dm.mech_id in active_ids:
                continue
            out.append(
                Rule(
                    rule_id=f"hitsa_retain:{dm.mech_id}",
                    kind=dm.kind,
                    description=f"RETAIN {dm.mech_id} (family={dm.family_id}, w={dm.saved_weight:+.3f})",
                    spec={"indices": list(dm.indices), "family_id": dm.family_id, "is_parent": bool(dm.is_parent)},
                    polarity=+1 if dm.saved_weight >= 0 else -1,
                    weight=float(dm.saved_weight),
                    description_length=DescriptionLength(struct_bits=float(dm.stored_bits)),
                    provenance=Provenance(
                        origin="san.itsa.HierarchicalTriPermissionITSA",
                        lifecycle_state="dormant",
                        op="retain_permission",
                    ),
                )
            )
        return out

    def checkpoint(self) -> Any:
        """Snapshot ALL mutable state (dormant tree, queues, buffers, counters, revision history)."""
        e = self._engine
        counters = {
            "n_investigate_events": int(e.n_investigate_events),
            "n_retain_only_events": int(e.n_retain_only_events),
            "n_predict_promotions": int(e.n_predict_promotions),
            "n_parent_revivals": int(e.n_parent_revivals),
            "n_child_directed_revivals": int(e.n_child_directed_revivals),
            "n_parent_to_child_refinements": int(e.n_parent_to_child_refinements),
            "n_demotions_to_retain": int(e.n_demotions_to_retain),
            "n_inventions": int(e.n_inventions),
            "total_dormant_probes": int(e.total_dormant_probes),
            "total_candidate_evals": int(e.total_candidate_evals),
        }
        return (
            copy.deepcopy(e.dormant_tree),
            copy.deepcopy(e.retain_confirm_queue),
            copy.deepcopy(e.predict_mechs),
            set(e.investigating_ids),
            list(e.win_X),
            list(e.win_y),
            list(e.win_base),
            int(e.t_ep),
            float(e.blindness_cusum),
            float(e.ema_resid_var),
            int(e.last_inv_t),
            list(e.events),
            int(self._seen_events),
            counters,
            list(self.revision_history.records),
            [(np.array(x, dtype=np.float64, copy=True), float(y)) for x, y in self._pending_obs],
        )

    def rollback(self, snapshot: Any) -> None:
        (
            dt, rcq, pm, inv_ids, wx, wy, wb, t_ep, bc, erv, lit, evs, seen, counters, rev_recs, pend
        ) = snapshot
        e = self._engine
        e.dormant_tree = copy.deepcopy(dt)
        e.retain_confirm_queue = copy.deepcopy(rcq)
        e.predict_mechs = copy.deepcopy(pm)
        e.investigating_ids = set(inv_ids)
        e.win_X = list(wx)
        e.win_y = list(wy)
        e.win_base = list(wb)
        e.t_ep = int(t_ep)
        e.blindness_cusum = float(bc)
        e.ema_resid_var = float(erv)
        e.last_inv_t = int(lit)
        e.events = list(evs)
        for k, v in counters.items():
            setattr(e, k, int(v))
        self._seen_events = int(seen)
        self.revision_history = RevisionHistory(records=list(rev_recs))
        self._pending_obs = [(np.array(x, dtype=np.float64, copy=True), float(y)) for x, y in pend]


__all__ = ["HierarchicalTriPermissionITSA"]
