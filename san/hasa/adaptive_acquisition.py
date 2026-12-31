"""Adaptive Probe-Confirm-Reconsider Acquisition Controller (`san.hasa.adaptive_acquisition`).

Operationalizes inexpensive exploration, independent confirmation, and reconsideration of
previously rejected directions for H-ASA:

  1. **Cheap Exploration Before Commitment:** Uncertain sources are first screened on a small
     probe budget using cross-fitted, ridge-regularized, null-calibrated empirical projection
     (`estimate_empirical_projection_detailed`) rather than in-sample correlations.
  2. **Stronger Independent Confirmation Gate:** Full acquisition of a source is only accepted
     into the predictor when it improves the stated downstream loss on an **independent
     confirmation group** (disjoint from the probe/fitting groups) without increasing
     catastrophic tail error beyond tolerance.
  3. **Reconsideration Pool (No Permanent Rejection):** Sources initially rejected (e.g., because
     they are individually uninformative until an enabling/complementary source arrives) remain
     in `rejected_pool` and are re-evaluated whenever residuals change or via a small random
     audit disclosure budget.
  4. **Explicit Epistemic Provenance:** Every source carries `evidence_level`
     (`"assumed"` -> `"estimated_cross_fitted"` -> `"experimentally_demonstrated"`), recording
     predicted vs. realized downstream utility, costs, and negative findings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .experimental_direction import (
    EmpiricalProjectionReport,
    estimate_empirical_projection_detailed,
)
from .version import HASA_VERSION


@dataclass
class SourceAcquisitionRecord:
    """Audit record for one candidate data source during an adaptive discovery episode."""

    name: str
    probe_cost: float
    full_cost: float
    status: str = "unexplored"             # "unexplored" | "probed" | "accepted" | "rejected_reconsider"
    evidence_level: str = "assumed"        # "assumed" | "estimated_cross_fitted" | "experimentally_demonstrated"
    predicted_gain: float = 0.0
    probe_oof_r2: float = 0.0
    probe_p_value: float = 1.0
    realized_val_gain: Optional[float] = None
    realized_cat_delta: Optional[float] = None
    spent_cost: float = 0.0
    times_probed: int = 0
    times_reconsidered: int = 0
    was_recovered_after_rejection: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "evidence_level": self.evidence_level,
            "probe_cost": round(float(self.probe_cost), 4),
            "full_cost": round(float(self.full_cost), 4),
            "spent_cost": round(float(self.spent_cost), 4),
            "predicted_gain": round(float(self.predicted_gain), 6),
            "probe_oof_r2": round(float(self.probe_oof_r2), 5),
            "probe_p_value": round(float(self.probe_p_value), 5),
            "realized_val_gain": None if self.realized_val_gain is None else round(float(self.realized_val_gain), 6),
            "realized_cat_delta": None if self.realized_cat_delta is None else round(float(self.realized_cat_delta), 6),
            "times_probed": int(self.times_probed),
            "times_reconsidered": int(self.times_reconsidered),
            "was_recovered_after_rejection": bool(self.was_recovered_after_rejection),
            "notes": list(self.notes),
        }


@dataclass
class AdaptiveAcquisitionTrace:
    """Full provenance trace of an adaptive probe-confirm-reconsider episode."""

    strategy: str
    budget: float
    total_spent: float
    accepted_sources: List[str]
    rejected_pool: List[str]
    recovered_after_rejection: List[str]
    records: Dict[str, SourceAcquisitionRecord]
    baseline_val_loss: float
    final_val_loss: float
    baseline_val_cat_rate: float
    final_val_cat_rate: float
    evicted_by_active_doubt: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hasa_version": HASA_VERSION,
            "strategy": self.strategy,
            "budget": round(float(self.budget), 4),
            "total_spent": round(float(self.total_spent), 4),
            "accepted_sources": list(self.accepted_sources),
            "rejected_pool": list(self.rejected_pool),
            "recovered_after_rejection": list(self.recovered_after_rejection),
            "evicted_by_active_doubt": list(self.evicted_by_active_doubt),
            "baseline_val_loss": round(float(self.baseline_val_loss), 6),
            "final_val_loss": round(float(self.final_val_loss), 6),
            "val_loss_improvement": round(float(self.baseline_val_loss - self.final_val_loss), 6),
            "baseline_val_cat_rate": round(float(self.baseline_val_cat_rate), 6),
            "final_val_cat_rate": round(float(self.final_val_cat_rate), 6),
            "records": {k: v.to_dict() for k, v in self.records.items()},
        }


def _fit_ridge_predictor(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray) -> np.ndarray:
    """Scale-invariant cross-validated ridge regression (no external deps, safe for p > n)."""
    n_tr, p = X_tr.shape
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z_tr = (X_tr - mu) / sd
    Z_ev = (X_ev - mu) / sd
    y_mu = float(np.mean(y_tr))
    yc = y_tr - y_mu

    # Fast inner ridge selection via GCV / analytic Woodbury for p > n
    best_alpha = max(1.0, float(p))
    if n_tr >= 12:
        # 3-fold inner split on training rows to pick alpha cleanly
        alphas = (0.05, 0.5, 2.0, 10.0, 50.0, 200.0)
        idx = np.arange(n_tr)
        best_err = float("inf")
        for a in alphas:
            a_eff = float(a) * max(1.0, float(p) / max(float(n_tr), 1.0))
            errs = []
            for f in range(3):
                vm = (idx % 3) == f
                tm = ~vm
                Zt, Zv = Z_tr[tm], Z_tr[vm]
                yt, yv = yc[tm], yc[vm]
                if p <= Zt.shape[0]:
                    w = np.linalg.solve(Zt.T @ Zt + a_eff * np.eye(p), Zt.T @ yt)
                else:
                    w = Zt.T @ np.linalg.solve(Zt @ Zt.T + a_eff * np.eye(Zt.shape[0]), yt)
                errs.append(float(np.mean((yv - Zv @ w) ** 2)))
            me = float(np.mean(errs))
            if me < best_err:
                best_err = me
                best_alpha = a_eff
    else:
        best_alpha = max(1.0, float(p))

    if p <= n_tr:
        w = np.linalg.solve(Z_tr.T @ Z_tr + best_alpha * np.eye(p), Z_tr.T @ yc)
    else:
        w = Z_tr.T @ np.linalg.solve(Z_tr @ Z_tr.T + best_alpha * np.eye(n_tr), yc)
    return y_mu + Z_ev @ w


class AdaptiveExplorationController:
    """Runs blinded probe -> cross-fitted screen -> independent confirmation -> reconsideration."""

    def __init__(
        self,
        *,
        probe_p_threshold: float = 0.12,
        probe_r2_threshold: float = 0.015,
        min_confirm_rel_improvement: float = 0.01,
        max_cat_rate_increase: float = 0.015,
        reconsider_audit_budget_frac: float = 0.15,
        enable_pair_probe_reconsideration: bool = True,
        prior_resistance: float = 0.0,
        enable_active_doubt: bool = False,
        max_worst_group_regret: float = 0.20,
        seed: int = 0,
    ) -> None:
        self.probe_p_threshold = float(probe_p_threshold)
        self.probe_r2_threshold = float(probe_r2_threshold)
        self.min_confirm_rel_improvement = float(min_confirm_rel_improvement)
        self.max_cat_rate_increase = float(max_cat_rate_increase)
        self.reconsider_audit_budget_frac = float(reconsider_audit_budget_frac)
        self.enable_pair_probe_reconsideration = bool(enable_pair_probe_reconsideration)
        self.prior_resistance = max(0.0, float(prior_resistance))
        self.enable_active_doubt = bool(enable_active_doubt)
        self.max_worst_group_regret = float(max_worst_group_regret)
        self.seed = int(seed)

    @staticmethod
    def _worst_group_mae_regret(
        y_true: np.ndarray,
        pred_new: np.ndarray,
        pred_ref: np.ndarray,
        groups: Optional[np.ndarray],
    ) -> float:
        err_n = np.abs(y_true - pred_new)
        err_r = np.abs(y_true - pred_ref)
        if groups is not None and len(np.unique(groups)) >= 2:
            worst = -1.0
            for g in np.unique(groups):
                m = groups == g
                if int(np.sum(m)) < 3:
                    continue
                mn = float(np.mean(err_n[m]))
                mr = float(np.mean(err_r[m]))
                worst = max(worst, (mn - mr) / max(mr, 1e-6))
            return 0.0 if worst < -0.5 else worst
        if len(y_true) < 12:
            return 0.0
        qs = np.quantile(y_true, [0.25, 0.50, 0.75])
        bins = np.digitize(y_true, qs)
        worst = -1.0
        for b in range(4):
            m = bins == b
            if int(np.sum(m)) < 3:
                continue
            mn = float(np.mean(err_n[m]))
            mr = float(np.mean(err_r[m]))
            worst = max(worst, (mn - mr) / max(mr, 1e-6))
        return 0.0 if worst < -0.5 else worst

    @staticmethod
    def _loss_and_cat(y_true: np.ndarray, y_pred: np.ndarray, cat_thresh: float) -> Tuple[float, float]:
        err = np.abs(y_true - y_pred)
        mse = float(np.mean((y_true - y_pred) ** 2))
        cat = float(np.mean(err > cat_thresh))
        return mse, cat

    @staticmethod
    def _augment_features(
        base_X: np.ndarray,
        accepted_blocks: Sequence[np.ndarray],
        extra_blocks: Sequence[np.ndarray] = (),
        add_interactions_with_last: bool = False,
    ) -> np.ndarray:
        """Assemble feature matrix; optionally include low-dim multiplicative interaction terms."""
        blocks = [base_X] + list(accepted_blocks) + list(extra_blocks)
        # Filter zero-column placeholders
        non_empty = [b for b in blocks if b.ndim == 2 and b.shape[1] > 0]
        X = np.hstack(non_empty) if non_empty else base_X
        if add_interactions_with_last:
            # Allow bounded pairwise bilinear interactions across ALL low-dim (<=4 cols) blocks
            # (handles both single-source additions and complementary bundles like (c, z) -> c * z!)
            all_low = [b for b in blocks if b.ndim == 2 and 0 < b.shape[1] <= 4]
            inter_cols = []
            for bi in range(len(all_low)):
                for bj in range(bi + 1, len(all_low)):
                    eb, nb = all_low[bi], all_low[bj]
                    for i in range(eb.shape[1]):
                        for j in range(nb.shape[1]):
                            inter_cols.append((eb[:, i] * nb[:, j])[:, None])
            if inter_cols:
                X = np.hstack([X] + inter_cols)
        return X

    def run_episode(
        self,
        *,
        X_base_fit: np.ndarray,
        y_fit: np.ndarray,
        groups_fit: Optional[np.ndarray],
        X_base_confirm: np.ndarray,
        y_confirm: np.ndarray,
        source_specs: Sequence[Dict[str, Any]],
        budget: float,
        probe_reveal_fn: Callable[[str], np.ndarray],
        full_reveal_fn: Callable[[str], Tuple[np.ndarray, np.ndarray]],
        allow_interactions: bool = False,
        groups_confirm: Optional[np.ndarray] = None,
    ) -> AdaptiveAcquisitionTrace:
        """Execute blinded adaptive acquisition on fitting + independent confirmation splits.

        `probe_reveal_fn(name)` returns ONLY fitting-split features `X_src_fit` (cheap probe).
        `full_reveal_fn(name)` returns `(X_src_fit, X_src_confirm)` after committing full cost.
        Untouched test data is NEVER passed to this controller!
        """
        rng = np.random.default_rng(self.seed)
        cat_thresh = max(1e-6, 2.5 * float(np.std(y_fit)))

        # Baseline model strictly fitted on fit split, scored on independent confirm split
        pred_fit = _fit_ridge_predictor(X_base_fit, y_fit, X_base_fit)
        pred_conf = _fit_ridge_predictor(X_base_fit, y_fit, X_base_confirm)
        base_conf_pred = pred_conf.copy()
        cur_conf_loss, cur_conf_cat = self._loss_and_cat(y_confirm, pred_conf, cat_thresh)
        base_conf_loss, base_conf_cat = cur_conf_loss, cur_conf_cat
        cur_resid_fit = y_fit - pred_fit
        evicted_by_doubt: List[str] = []

        records: Dict[str, SourceAcquisitionRecord] = {}
        for sp in source_specs:
            records[sp["name"]] = SourceAcquisitionRecord(
                name=sp["name"],
                probe_cost=float(sp["probe_cost"]),
                full_cost=float(sp["full_cost"]),
            )
        spec_by_name = {sp["name"]: sp for sp in source_specs}

        spent = 0.0
        accepted_names: List[str] = []
        accepted_fit_blocks: List[np.ndarray] = []
        accepted_conf_blocks: List[np.ndarray] = []
        probed_fit_cache: Dict[str, np.ndarray] = {}
        full_acquired_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        recovered_after_rej: List[str] = []
        # Track bundles that failed independent confirmation under the CURRENT residual state.
        # Cleared whenever an accepted discovery genuinely updates the residual vector!
        failed_bundles_this_residual: set[Tuple[str, ...]] = set()
        failed_singles_this_residual: set[str] = set()

        def _screen_on_residual(name: str, resid_vec: np.ndarray, X_src_fit: np.ndarray, round_idx: int) -> EmpiricalProjectionReport:
            # Also include bilinear interaction with already-accepted low-dim blocks if enabled
            if allow_interactions and X_src_fit.shape[1] <= 4 and (accepted_fit_blocks or X_base_fit.shape[1] <= 4):
                cand_mat = self._augment_features(
                    np.zeros((X_src_fit.shape[0], 0)),
                    [],
                    [X_src_fit],
                    add_interactions_with_last=False,
                )
                extra_cols = [cand_mat]
                for eb in ([X_base_fit] + accepted_fit_blocks):
                    if 0 < eb.shape[1] <= 4:
                        for i in range(eb.shape[1]):
                            for j in range(X_src_fit.shape[1]):
                                extra_cols.append((eb[:, i] * X_src_fit[:, j])[:, None])
                screen_X = np.hstack(extra_cols)
            else:
                screen_X = X_src_fit
            return estimate_empirical_projection_detailed(
                screen_X,
                resid_vec[:, None],
                axes=("target_residual",),
                groups=groups_fit,
                n_splits=5,
                n_null_permutations=64,
                seed=self.seed + 31 * round_idx + (hash(name) % 997),
            )

        # Round 1: Cheap exploratory probes prioritized by lowest probe cost first!
        ordered_for_probe = sorted(source_specs, key=lambda s: (float(s["probe_cost"]), float(s["full_cost"])))
        probe_budget_cap = budget * (1.0 - 0.15)  # Always leave room to commit if probes find strong signal

        for sp in ordered_for_probe:
            nm = sp["name"]
            rec = records[nm]
            if spent + rec.probe_cost > min(budget, probe_budget_cap) + 1e-9:
                rec.status = "rejected_reconsider"
                rec.notes.append("Skipped initial probe due to budget cap; retained for reconsideration.")
                continue
            X_probe = probe_reveal_fn(nm)
            spent += rec.probe_cost
            rec.spent_cost += rec.probe_cost
            rec.times_probed += 1
            probed_fit_cache[nm] = X_probe

            rep = _screen_on_residual(nm, cur_resid_fit, X_probe, round_idx=1)
            rec.evidence_level = "estimated_cross_fitted"
            rec.probe_oof_r2 = float(rep.oof_r2_per_axis["target_residual"])
            rec.probe_p_value = float(rep.null_p_value)
            rec.predicted_gain = max(0.0, rec.probe_oof_r2) * float(np.var(cur_resid_fit))

            if rec.probe_p_value <= self.probe_p_threshold and rec.probe_oof_r2 >= self.probe_r2_threshold:
                rec.status = "probed"
                rec.notes.append(f"Passed cross-fitted probe (oof_r2={rec.probe_oof_r2:.3f}, p={rec.probe_p_value:.3f}).")
            else:
                rec.status = "rejected_reconsider"
                rec.notes.append(f"Deferred to reconsideration pool after probe (oof_r2={rec.probe_oof_r2:.3f}, p={rec.probe_p_value:.3f}).")

        # Iterative commit -> confirm -> reconsider loop (handles complementary / enabling discoveries!)
        max_rounds = len(source_specs) + 2
        for round_idx in range(2, max_rounds + 2):
            # Step A: Check single-source candidates currently passing probe (skip bundles that already failed confirm on this residual)
            candidates: List[Tuple[float, str, Optional[str]]] = []
            for nm, rec in records.items():
                if rec.status == "probed" and (nm,) not in failed_bundles_this_residual:
                    rem_cost = 0.0 if nm in full_acquired_cache else max(0.0, rec.full_cost - (rec.probe_cost if nm in probed_fit_cache else 0.0))
                    if spent + rem_cost <= budget + 1e-9:
                        eff = rec.predicted_gain / max(rem_cost, 1e-6)
                        candidates.append((eff, nm, None))

            # Step B: Check complementary PAIRS among probed/reconsider low-dim sources (2-step enabling!)
            # Exclude sources that JUST failed independent confirmation with harmful/shift error on this residual.
            if self.enable_pair_probe_reconsideration:
                probed_not_accepted = [
                    nm for nm, rec in records.items()
                    if nm in probed_fit_cache
                    and rec.status in ("probed", "rejected_reconsider")
                    and nm not in failed_singles_this_residual
                    and probed_fit_cache[nm].shape[1] <= 4
                ]
                for i in range(len(probed_not_accepted)):
                    for j in range(i + 1, len(probed_not_accepted)):
                        n1, n2 = probed_not_accepted[i], probed_not_accepted[j]
                        pair_key = tuple(sorted((n1, n2)))
                        if pair_key in failed_bundles_this_residual:
                            continue
                        r1, r2 = records[n1], records[n2]
                        c1 = 0.0 if n1 in full_acquired_cache else max(0.0, r1.full_cost - r1.probe_cost)
                        c2 = 0.0 if n2 in full_acquired_cache else max(0.0, r2.full_cost - r2.probe_cost)
                        if spent + c1 + c2 > budget + 1e-9:
                            continue
                        X1, X2 = probed_fit_cache[n1], probed_fit_cache[n2]
                        cols = [X1, X2]
                        if allow_interactions:
                            for a in range(X1.shape[1]):
                                for b in range(X2.shape[1]):
                                    cols.append((X1[:, a] * X2[:, b])[:, None])
                        X_pair = np.hstack(cols)
                        rep_pair = estimate_empirical_projection_detailed(
                            X_pair,
                            cur_resid_fit[:, None],
                            axes=("target_residual",),
                            groups=groups_fit,
                            n_splits=5,
                            n_null_permutations=64,
                            seed=self.seed + 101 * round_idx + i * 17 + j,
                        )
                        pair_r2 = float(rep_pair.oof_r2_per_axis["target_residual"])
                        pair_p = float(rep_pair.null_p_value)
                        # Must show strong synergistic jump beyond BOTH individual probes AND beyond their sum!
                        synergy_r2 = pair_r2 - max(0.0, r1.probe_oof_r2) - max(0.0, r2.probe_oof_r2)
                        if (
                            pair_p <= self.probe_p_threshold
                            and pair_r2 >= max(self.probe_r2_threshold * 1.5, 0.05)
                            and synergy_r2 > 0.05
                        ):
                            pair_gain = pair_r2 * float(np.var(cur_resid_fit))
                            candidates.append((pair_gain / max(c1 + c2, 1e-6), n1, n2))

            if not candidates:
                # Step C: Small audit disclosure on one unprobed rejected source if audit budget allows
                unprobed_rej = [
                    nm for nm, rec in records.items()
                    if rec.status == "rejected_reconsider" and nm not in probed_fit_cache
                    and spent + rec.probe_cost <= budget + 1e-9
                ]
                if unprobed_rej and spent < budget * self.reconsider_audit_budget_frac:
                    pick = str(rng.choice(unprobed_rej))
                    rec = records[pick]
                    X_p = probe_reveal_fn(pick)
                    spent += rec.probe_cost
                    rec.spent_cost += rec.probe_cost
                    rec.times_probed += 1
                    rec.times_reconsidered += 1
                    probed_fit_cache[pick] = X_p
                    rep = _screen_on_residual(pick, cur_resid_fit, X_p, round_idx)
                    rec.probe_oof_r2 = float(rep.oof_r2_per_axis["target_residual"])
                    rec.probe_p_value = float(rep.null_p_value)
                    rec.predicted_gain = max(0.0, rec.probe_oof_r2) * float(np.var(cur_resid_fit))
                    if rec.probe_p_value <= self.probe_p_threshold and rec.probe_oof_r2 >= self.probe_r2_threshold:
                        rec.status = "probed"
                        continue
                break

            candidates.sort(key=lambda x: x[0], reverse=True)
            _, chosen_1, chosen_2 = candidates[0]
            bundle = [chosen_1] if chosen_2 is None else [chosen_1, chosen_2]

            # Pay remaining full acquisition cost and reveal full fit + confirm blocks
            new_fit_blocks = []
            new_conf_blocks = []
            for nm in bundle:
                rec = records[nm]
                if nm not in full_acquired_cache:
                    rem_cost = max(0.0, rec.full_cost - (rec.probe_cost if nm in probed_fit_cache else 0.0))
                    spent += rem_cost
                    rec.spent_cost += rem_cost
                    full_acquired_cache[nm] = full_reveal_fn(nm)
                xf, xc = full_acquired_cache[nm]
                new_fit_blocks.append(xf)
                new_conf_blocks.append(xc)

            # Independent Confirmation Gate (+ optional prior resistance & Active Doubt subgroup veto!)
            X_try_fit = self._augment_features(X_base_fit, accepted_fit_blocks, new_fit_blocks, add_interactions_with_last=allow_interactions)
            X_try_conf = self._augment_features(X_base_confirm, accepted_conf_blocks, new_conf_blocks, add_interactions_with_last=allow_interactions)
            pred_try_conf = _fit_ridge_predictor(X_try_fit, y_fit, X_try_conf)
            new_conf_loss, new_conf_cat = self._loss_and_cat(y_confirm, pred_try_conf, cat_thresh)
            val_gain = cur_conf_loss - new_conf_loss
            rel_gain = val_gain / max(cur_conf_loss, 1e-12)
            cat_delta = new_conf_cat - cur_conf_cat
            req_rel_gain = self.min_confirm_rel_improvement + self.prior_resistance
            subgroup_ok = True
            if self.enable_active_doubt:
                w_reg = self._worst_group_mae_regret(y_confirm, pred_try_conf, base_conf_pred, groups_confirm)
                if w_reg > self.max_worst_group_regret:
                    subgroup_ok = False

            accepted_gate = (rel_gain >= req_rel_gain) and (cat_delta <= self.max_cat_rate_increase) and subgroup_ok
            for nm in bundle:
                rec = records[nm]
                rec.evidence_level = "experimentally_demonstrated"
                rec.realized_val_gain = val_gain / len(bundle)
                rec.realized_cat_delta = cat_delta
                was_prev_rejected = (rec.status == "rejected_reconsider")
                if accepted_gate:
                    rec.status = "accepted"
                    if was_prev_rejected:
                        rec.was_recovered_after_rejection = True
                        recovered_after_rej.append(nm)
                    rec.notes.append(
                        f"CONFIRMED on independent split (val_gain={val_gain:.4f}, rel={100*rel_gain:.1f}%, cat_delta={cat_delta:+.4f})."
                    )
                else:
                    rec.status = "rejected_reconsider"
                    rec.notes.append(
                        f"REJECTED by independent confirm gate (val_gain={val_gain:.4f}, cat_delta={cat_delta:+.4f}); retained in pool."
                    )

            if accepted_gate:
                accepted_names.extend(bundle)
                accepted_fit_blocks.extend(new_fit_blocks)
                accepted_conf_blocks.extend(new_conf_blocks)
                cur_conf_loss = new_conf_loss
                cur_conf_cat = new_conf_cat

                # Optional Active Doubt leave-one-out eviction across previously accepted sources
                if self.enable_active_doubt and len(accepted_names) >= 2:
                    idx_loo = 0
                    while idx_loo < len(accepted_names) and len(accepted_names) >= 2:
                        loo_fit = [b for k, b in enumerate(accepted_fit_blocks) if k != idx_loo]
                        loo_conf = [b for k, b in enumerate(accepted_conf_blocks) if k != idx_loo]
                        X_lf = self._augment_features(X_base_fit, loo_fit, [], add_interactions_with_last=allow_interactions)
                        X_lc = self._augment_features(X_base_confirm, loo_conf, [], add_interactions_with_last=allow_interactions)
                        p_lc = _fit_ridge_predictor(X_lf, y_fit, X_lc)
                        loo_loss, loo_cat = self._loss_and_cat(y_confirm, p_lc, cat_thresh)
                        # If dropping source idx_loo keeps loss within (min_confirm_rel_improvement + prior_resistance), evict it!
                        if loo_loss <= cur_conf_loss * (1.0 + self.min_confirm_rel_improvement * 0.5) and loo_cat <= cur_conf_cat + 1e-9:
                            ev_nm = accepted_names.pop(idx_loo)
                            accepted_fit_blocks.pop(idx_loo)
                            accepted_conf_blocks.pop(idx_loo)
                            cur_conf_loss, cur_conf_cat = loo_loss, loo_cat
                            records[ev_nm].status = "rejected_reconsider"
                            records[ev_nm].notes.append("EVICTED by Active Doubt leave-one-out check (superseded).")
                            evicted_by_doubt.append(ev_nm)
                        else:
                            idx_loo += 1
                # Residual changed! Re-open failed bundles for reconsideration (except overtly harmful shift decoys)
                failed_bundles_this_residual.clear()
                failed_singles_this_residual = {
                    nm for nm in failed_singles_this_residual
                    if records[nm].realized_val_gain is not None and records[nm].realized_val_gain < -0.1 * base_conf_loss
                }

                # Recompute fit residuals & RECONSIDER every previously rejected probed source!
                X_cur_fit = self._augment_features(X_base_fit, accepted_fit_blocks, [], add_interactions_with_last=allow_interactions)
                pred_cur_fit = _fit_ridge_predictor(X_cur_fit, y_fit, X_cur_fit)
                cur_resid_fit = y_fit - pred_cur_fit

                for nm, rec in records.items():
                    if (
                        rec.status == "rejected_reconsider"
                        and nm in probed_fit_cache
                        and nm not in failed_singles_this_residual
                    ):
                        rec.times_reconsidered += 1
                        rep_re = _screen_on_residual(nm, cur_resid_fit, probed_fit_cache[nm], round_idx + 100)
                        rec.probe_oof_r2 = float(rep_re.oof_r2_per_axis["target_residual"])
                        rec.probe_p_value = float(rep_re.null_p_value)
                        rec.predicted_gain = max(0.0, rec.probe_oof_r2) * float(np.var(cur_resid_fit))
                        if rec.probe_p_value <= self.probe_p_threshold and rec.probe_oof_r2 >= self.probe_r2_threshold:
                            rec.status = "probed"
                            rec.notes.append(
                                f"Woke up on reconsideration after {bundle} (oof_r2={rec.probe_oof_r2:.3f}, p={rec.probe_p_value:.3f})!"
                            )
            else:
                failed_bundles_this_residual.add(tuple(sorted(bundle)))
                if len(bundle) == 1:
                    failed_singles_this_residual.add(bundle[0])

        rejected_pool = [nm for nm, rec in records.items() if rec.status != "accepted"]
        return AdaptiveAcquisitionTrace(
            strategy="adaptive_probe_confirm_reconsider",
            budget=budget,
            total_spent=spent,
            accepted_sources=accepted_names,
            rejected_pool=rejected_pool,
            recovered_after_rejection=recovered_after_rej,
            records=records,
            baseline_val_loss=base_conf_loss,
            final_val_loss=cur_conf_loss,
            baseline_val_cat_rate=base_conf_cat,
            final_val_cat_rate=cur_conf_cat,
            evicted_by_active_doubt=evicted_by_doubt,
        )
