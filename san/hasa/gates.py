"""Tier 0 Inviolable Gatekeeper & Lean-4 Parallel EKI Orthogonality Checks (`san.hasa.gates`).

Operationalizes:
  - Immutable acceptance gating via `san.guards.kraft.kraft_selection_bits` and
    `san.eval.metrics.detect_overfitting_and_memorization` on an untouched `val_confirm` split.
  - Exact algebraic checks from `adversarial_self_abstractor/proofs/ParallelEKITheory.lean`:
      * Theorem 1 & 2 (`parallel_eki_ambiguity_decomposition`): Krogh–Vedelsby diversity gain.
      * Theorem 3 (`parallel_eki_beats_both_pillars_when_orthogonal`): exact sub-min condition
        `<e1, e2> < min(||e1||^2, ||e2||^2)` and optimal convex weights.
      * Theorem 4 (`echo_chamber_parallel_eki_loses_on_mdl`): F31 echo-chamber pruning.
      * Theorem 5 (`unnormalized_parallel_sum_common_mode_overshoot`): convex/ridge normalization.
      * Theorem 6 (`kraft_multiplicity_phase_boundary`): Kraft selection tax vs. diversity gain.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.core.types import Prediction, UncertaintyEstimate
from san.eval.metrics import (
    detect_overfitting_and_memorization,
    evaluate_predictor_f45,
)
from san.guards.kraft import kraft_selection_bits

from .types import (
    CandidateEvaluation,
    MissionSpec,
    ParallelEKIOrthogonalityReport,
    PillarProposal,
)


def _gaussian_residual_bits(mse: float, n_samples: int) -> float:
    """Two-part Gaussian residual code length in bits: (N/2) * log2(max(mse, 1e-12))."""
    n = max(1, int(n_samples))
    return 0.5 * float(n) * math.log2(max(float(mse), 1e-12))


def _student_t_residual_bits(errors: np.ndarray, nu: float = 5.0) -> float:
    """Heavy-tail Student-t residual code length in bits (robust to 1% extreme outliers)."""
    e = np.asarray(errors, dtype=np.float64).ravel()
    if e.size == 0:
        return 0.0
    nu_f = max(float(nu), 1.0)
    mad = max(1.4826 * float(np.median(np.abs(e - float(np.median(e))))), 1e-6)
    s2 = mad * mad
    return float(
        0.5 * (nu_f + 1.0) * np.sum(np.log2(1.0 + (e * e) / (nu_f * s2)))
        + float(len(e)) * math.log2(mad)
    )


def _soft_damp_pillars(
    Ps: np.ndarray,
    Pc: np.ndarray,
    c_mad: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smoothly damp extreme OOD pillar excursions beyond `c_mad * MAD` via `asinh`."""
    med = np.median(Ps, axis=0)
    mad = np.maximum(1.4826 * np.median(np.abs(Ps - med[None, :]), axis=0), 1e-3)
    s = float(c_mad) * mad
    Ps_d = med[None, :] + s[None, :] * np.arcsinh((Ps - med[None, :]) / s[None, :])
    Pc_d = med[None, :] + s[None, :] * np.arcsinh((Pc - med[None, :]) / s[None, :])
    return Ps_d, Pc_d, med, s


def check_parallel_eki_orthogonality(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    name_a: str = "pillar_a",
    name_b: str = "pillar_b",
    echo_corr_threshold: float = 0.995,
) -> ParallelEKIOrthogonalityReport:
    """Evaluate exact Lean 4 `ParallelEKITheory` Theorems 1–4 criteria for two parallel EKI pillars.

    Computes exact error vectors `e_a = y - pred_a`, `e_b = y - pred_b`, tests the exact
    sub-min optimality criterion `<e_a, e_b> < min(||e_a||^2, ||e_b||^2)` (Theorem 3),
    computes optimal convex weights `w_a = (B - C)/(A + B - 2C)`, `w_b = 1 - w_a`,
    computes the Krogh–Vedelsby diversity gain `w_a * w_b * ||e_a - e_b||^2 / N` (Theorem 1),
    and detects F31 echo chambers (`corr(e_a, e_b) >= echo_corr_threshold`, Theorem 4).
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    pa = np.asarray(pred_a, dtype=np.float64).ravel()
    pb = np.asarray(pred_b, dtype=np.float64).ravel()
    n = max(1, int(y.size))

    ea = y - pa
    eb = y - pb
    A = float(np.dot(ea, ea))
    B = float(np.dot(eb, eb))
    C = float(np.dot(ea, eb))

    denom_corr = math.sqrt(max(A * B, 1e-18))
    err_corr = float(np.clip(C / denom_corr, -1.0, 1.0)) if denom_corr > 1e-12 else 1.0

    # Partial correlation of pred_b with y controlling linearly for pred_a
    pa_c = pa - float(np.mean(pa))
    pb_c = pb - float(np.mean(pb))
    y_c = y - float(np.mean(y))
    va = float(np.dot(pa_c, pa_c))
    if va > 1e-12:
        ry = y_c - (float(np.dot(pa_c, y_c)) / va) * pa_c
        rb = pb_c - (float(np.dot(pa_c, pb_c)) / va) * pa_c
    else:
        ry, rb = y_c, pb_c
    d_part = math.sqrt(max(float(np.dot(ry, ry)) * float(np.dot(rb, rb)), 1e-18))
    partial_r = float(np.dot(ry, rb) / d_part) if d_part > 1e-12 else 0.0

    # Lean Theorem 3 exact sub-min condition: C < A and C < B
    satisfies_submin = bool((C < A - 1e-12) and (C < B - 1e-12))
    denom_w = A + B - 2.0 * C
    if satisfies_submin and denom_w > 1e-12:
        wa = float((B - C) / denom_w)
        wb = float((A - C) / denom_w)
    elif A <= B:
        wa, wb = 1.0, 0.0
    else:
        wa, wb = 0.0, 1.0

    diff = ea - eb
    div_gain_mse = float(wa * wb * float(np.dot(diff, diff)) / float(n))
    is_echo = bool((err_corr >= float(echo_corr_threshold)) or (float(np.dot(diff, diff)) <= 1e-10 * max(A, B, 1.0)))

    return ParallelEKIOrthogonalityReport(
        pillar_a=name_a,
        pillar_b=name_b,
        norm_sq_a=A,
        norm_sq_b=B,
        cross_dot=C,
        error_corr=err_corr,
        satisfies_submin_theorem=satisfies_submin,
        is_f31_echo_chamber=is_echo,
        optimal_weight_a=wa,
        optimal_weight_b=wb,
        diversity_gain_mse=div_gain_mse,
        partial_corr_b_given_a=partial_r,
    )


def fit_convex_or_contrast_fusion(
    y_screen: np.ndarray,
    preds_screen: Sequence[np.ndarray],
    preds_confirm: Sequence[np.ndarray],
    *,
    mode: str = "convex",
    ridge_alpha: float = 1e-3,
    fit_intercept: bool = True,
    tail_damp_mad: Optional[float] = None,
    groups_screen: Optional[np.ndarray] = None,
    robust_delta: Optional[float] = None,
    anchor_mean: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Combine parallel EKI pillars strictly on `val_screen` — never on `val_confirm`.

    Modes:
      - `"convex"` (Lean Thm 1–3 & 5): nonnegative simplex weights (`sum w = 1`, zero common-mode
        overshoot!). Solved via closed-form exact Theorem 3 weights for `K=2` or projected
        simplex gradient descent for `K >= 3`.
      - `"contrast_ridge"` (Lean Thm 7): joint affine ridge regression (`y ~ b + sum w_i p_i`),
        which solves correlated contrast / suppressor mechanisms (`p1 - p2`, e.g., `esm2 - mpnn`)
        in a single parallel cycle where greedy sequential peeling freezes a biased weight.

    Optional heavy-tail / clustered-split hardening kwargs (opt-in so clean L2 Lean theorems
    remain bit-for-bit exact by default):
      - `tail_damp_mad`: smoothly damps extreme OOD pillar excursions beyond `c * MAD` via `asinh`.
      - `groups_screen`: within-cluster centering before fitting weights so small-cluster mean
        shifts cannot bias fusion slopes.
      - `robust_delta`: Huber-IRLS threshold for heavy-tailed residuals.
      - `anchor_mean`: explicit `val_screen`-scale reference mean for the intercept; when `None`
        and `groups_screen` is provided, defaults to Pillar 0's `val_screen` mean (avoiding
        intercept drift from a skewed small-cluster `y_screen` mean).

    Returns `(pred_screen_fused, pred_confirm_fused, weights, intercept)`.
    """
    y = np.asarray(y_screen, dtype=np.float64).ravel()
    Ps = np.column_stack([np.asarray(p, dtype=np.float64).ravel() for p in preds_screen])
    Pc = np.column_stack([np.asarray(p, dtype=np.float64).ravel() for p in preds_confirm])
    K = Ps.shape[1]

    if tail_damp_mad is not None and float(tail_damp_mad) > 0.0:
        Ps, Pc, _, _ = _soft_damp_pillars(Ps, Pc, c_mad=float(tail_damp_mad))

    if K == 1 and mode == "convex":
        w = np.array([1.0], dtype=np.float64)
        return Ps[:, 0].copy(), Pc[:, 0].copy(), w, 0.0

    if mode == "convex":
        if K == 2:
            rep = check_parallel_eki_orthogonality(y, Ps[:, 0], Ps[:, 1])
            w = np.array([rep.optimal_weight_a, rep.optimal_weight_b], dtype=np.float64)
        else:
            # Projected gradient descent onto the probability simplex {w >= 0, sum w = 1}
            E = y[:, None] - Ps
            G = (E.T @ E) / max(1, len(y))
            w = np.full(K, 1.0 / K, dtype=np.float64)
            L = max(float(np.linalg.norm(G, ord=2)), 1e-6)
            step = 1.0 / (2.0 * L)
            for _ in range(300):
                grad = 2.0 * (G @ w)
                v = w - step * grad
                # Euclidean projection onto unit simplex (Duchi et al., 2008)
                u = np.sort(v)[::-1]
                cssv = np.cumsum(u) - 1.0
                ind = np.arange(1, K + 1)
                cond = u - cssv / ind > 0
                rho = int(ind[cond][-1])
                theta = cssv[cond][-1] / float(rho)
                w = np.maximum(v - theta, 0.0)
        return Ps @ w, Pc @ w, w, 0.0

    if mode == "contrast_ridge":
        if groups_screen is not None or robust_delta is not None or anchor_mean is not None:
            P_fit, y_fit = Ps.copy(), y.copy()
            if groups_screen is not None:
                g_arr = np.asarray(groups_screen).ravel()
                for g in np.unique(g_arr):
                    mg = (g_arr == g)
                    if int(mg.sum()) >= 2:
                        P_fit[mg] -= Ps[mg].mean(axis=0, keepdims=True)
                        y_fit[mg] -= y[mg].mean()
            else:
                P_fit = P_fit - np.mean(P_fit, axis=0, keepdims=True)
                y_fit = y_fit - float(np.mean(y_fit))

            sw = np.ones(len(y_fit), dtype=np.float64)
            n_iters = 8 if (robust_delta is not None and float(robust_delta) > 0.0) else 1
            reg_mat = float(ridge_alpha) * np.eye(K, dtype=np.float64)
            w = np.zeros(K, dtype=np.float64)
            for _ in range(n_iters):
                Pw = P_fit * sw[:, None]
                w = np.linalg.solve(Pw.T @ P_fit + reg_mat, Pw.T @ y_fit)
                if robust_delta is not None and float(robust_delta) > 0.0:
                    r = y_fit - P_fit @ w
                    sw = 1.0 / np.maximum(1.0, np.abs(r) / float(robust_delta))
            if anchor_mean is not None:
                ref_mean = float(anchor_mean)
            elif groups_screen is not None:
                ref_mean = float(np.mean(Ps[:, 0]))
            else:
                ref_mean = float(np.mean(y))
            intercept = float(ref_mean - np.dot(np.mean(Ps, axis=0), w))
            return (intercept + Ps @ w), (intercept + Pc @ w), w.astype(np.float64), intercept

        if not fit_intercept:
            reg = np.eye(K, dtype=np.float64) * float(ridge_alpha)
            w = np.linalg.solve(Ps.T @ Ps + reg, Ps.T @ y).astype(np.float64)
            return (Ps @ w), (Pc @ w), w, 0.0

        # Standardize ridge penalty strictly on the weight block (intercept unpenalized)
        X_aug = np.column_stack([np.ones(len(y), dtype=np.float64), Ps])
        reg = np.eye(K + 1, dtype=np.float64) * float(ridge_alpha)
        reg[0, 0] = 0.0
        beta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
        intercept = float(beta[0])
        w = beta[1:].astype(np.float64)
        return (intercept + Ps @ w), (intercept + Pc @ w), w, intercept

    raise ValueError(f"Unknown fusion mode={mode!r}; expected 'convex' or 'contrast_ridge'.")


class Tier0Gatekeeper:
    """Immutable Tier 0 Evaluator & Acceptance Gate (Kraft MDL + Overfit Detector).

    Owns the untouched `val_confirm` split, cumulative search multiplicity counter,
    and hard physical/memorization invariants. No Tier 1/2/3 component may waive a rejection.
    """

    def __init__(
        self,
        mission: MissionSpec,
        y_confirm: np.ndarray,
        *,
        groups_confirm: Optional[np.ndarray] = None,
        familiarity_mask_confirm: Optional[np.ndarray] = None,
        y_screen: Optional[np.ndarray] = None,
    ) -> None:
        self.mission = mission
        self.y_confirm = np.asarray(y_confirm, dtype=np.float64).ravel()
        self.groups_confirm = None if groups_confirm is None else np.asarray(groups_confirm).ravel()
        self.familiarity_mask_confirm = (
            None if familiarity_mask_confirm is None else np.asarray(familiarity_mask_confirm, dtype=bool).ravel()
        )
        self.y_screen = None if y_screen is None else np.asarray(y_screen, dtype=np.float64).ravel()

        self.cumulative_candidates_tested: int = 0
        self.round_counter: int = 0
        # Initialize baseline as the mean predictor on confirm (zero-parameter null benchmark)
        mean_val = float(np.mean(self.y_screen)) if self.y_screen is not None else float(np.mean(self.y_confirm))
        base_errs = self.y_confirm - mean_val
        self._baseline_mse = float(np.mean(base_errs ** 2))
        self._baseline_errors: np.ndarray = base_errs.copy()
        self._baseline_q99: float = float(np.quantile(np.abs(base_errs), 0.99)) if len(base_errs) > 0 else 0.0
        self._champion_mse: float = self._baseline_mse
        self._champion_errors: np.ndarray = base_errs.copy()
        self._champion_q99: float = self._baseline_q99
        self._champion_struct_bits: float = 0.0
        self._champion_eval: Optional[CandidateEvaluation] = None
        self._champion_proposal: Optional[PillarProposal] = None
        # Prior-independent (zero-EKI, first-principles-only) shadow control & active-doubt audit log
        self._shadow_mse: float = self._baseline_mse
        self._shadow_errors: np.ndarray = base_errs.copy()
        self._shadow_q99: float = self._baseline_q99
        self._shadow_struct_bits: float = 0.0
        self._shadow_eval: Optional[CandidateEvaluation] = None
        self._shadow_proposal: Optional[PillarProposal] = None
        self.active_doubt_events: List[Dict[str, Any]] = []
        self.history: List[CandidateEvaluation] = []

    @property
    def champion_eval(self) -> Optional[CandidateEvaluation]:
        return self._champion_eval

    @property
    def champion_proposal(self) -> Optional[PillarProposal]:
        return self._champion_proposal

    @property
    def prior_independent_shadow_proposal(self) -> Optional[PillarProposal]:
        return self._shadow_proposal

    @staticmethod
    def _is_eki_proposal(proposal: PillarProposal) -> bool:
        if bool(proposal.provenance.get("uses_eki", False)):
            return True
        return proposal.role in ("2B_parallel_eki_scout", "3_consolidate")

    def _eki_resistance_tax(self, proposal: PillarProposal) -> float:
        base_res = max(0.0, float(self.mission.eki_resistance_bits))
        if base_res <= 0.0 or not self._is_eki_proposal(proposal):
            return 0.0
        ev_lvl = str(proposal.provenance.get("evidence_level", "assumed")).strip().lower()
        if ev_lvl == "experimentally_demonstrated":
            return 0.0
        if ev_lvl == "estimated_cross_fitted":
            return 0.5 * base_res
        return base_res

    def _worst_subgroup_regret(self, cand_errors: np.ndarray, ref_errors: np.ndarray) -> Tuple[float, str]:
        """Compute worst subgroup relative MAE degradation of `cand_errors` vs `ref_errors`."""
        abs_c = np.abs(cand_errors)
        abs_r = np.abs(ref_errors)
        if self.groups_confirm is not None and len(np.unique(self.groups_confirm)) >= 2:
            groups = self.groups_confirm
            uniq = np.unique(groups)
            worst_reg, worst_label = -1.0, "none"
            for g in uniq:
                m = groups == g
                if int(np.sum(m)) < 3:
                    continue
                mc = float(np.mean(abs_c[m]))
                mr = float(np.mean(abs_r[m]))
                reg = (mc - mr) / max(mr, 1e-6)
                if reg > worst_reg:
                    worst_reg = reg
                    worst_label = f"group={g}"
            return (0.0, "none") if worst_reg < -0.5 else (worst_reg, worst_label)
        # Fallback when no group labels supplied: split by target quartiles
        n = len(abs_c)
        if n < 12:
            return 0.0, "none"
        qs = np.quantile(self.y_confirm, [0.25, 0.50, 0.75])
        bins = np.digitize(self.y_confirm, qs)
        worst_reg, worst_label = -1.0, "none"
        for b in range(4):
            m = bins == b
            if int(np.sum(m)) < 3:
                continue
            mc = float(np.mean(abs_c[m]))
            mr = float(np.mean(abs_r[m]))
            reg = (mc - mr) / max(mr, 1e-6)
            if reg > worst_reg:
                worst_reg = reg
                worst_label = f"y_quartile={b}"
        return (0.0, "none") if worst_reg < -0.5 else (worst_reg, worst_label)

    def run_active_doubt_eviction(self, *, cycle_idx: int) -> Optional[Dict[str, Any]]:
        """Leave-one-out / prior-independent active-doubt audit against an anchored EKI champion.

        If the current champion relies on external EKI and the prior-independent first-principles
        shadow either (a) now matches/beats it once EKI resistance + structural complexity are priced,
        or (b) exposes a subgroup MAE regression exceeding `max_worst_group_regret_vs_shadow`,
        evict the anchored EKI champion and revert cleanly to the prior-independent shadow!
        """
        if not self.mission.enable_active_doubt:
            return None
        if self._champion_proposal is None or self._shadow_proposal is None:
            return None
        if not self._is_eki_proposal(self._champion_proposal):
            return None

        n_conf = len(self.y_confirm)
        if self.mission.student_t_nu is not None and float(self.mission.student_t_nu) > 0.0:
            nu_t = float(self.mission.student_t_nu)
            eki_adv_bits = _student_t_residual_bits(self._shadow_errors, nu=nu_t) - _student_t_residual_bits(self._champion_errors, nu=nu_t)
        else:
            eki_adv_bits = _gaussian_residual_bits(self._shadow_mse, n_conf) - _gaussian_residual_bits(self._champion_mse, n_conf)

        res_tax = self._eki_resistance_tax(self._champion_proposal)
        struct_extra = max(0.0, float(self._champion_struct_bits) - float(self._shadow_struct_bits))
        net_eki_adv = eki_adv_bits - struct_extra - res_tax
        worst_reg, worst_lbl = self._worst_subgroup_regret(self._champion_errors, self._shadow_errors)

        reason = None
        if net_eki_adv <= float(self.mission.min_confirm_gain_bits):
            reason = f"loo_shadow_parity(net_eki_adv={net_eki_adv:.2f}b <= {self.mission.min_confirm_gain_bits:.2f}b)"
        elif worst_reg > float(self.mission.max_worst_group_regret_vs_shadow):
            reason = f"active_doubt_subgroup_regret({worst_lbl}: {100.0 * worst_reg:+.1f}% > {100.0 * self.mission.max_worst_group_regret_vs_shadow:.1f}%)"

        if reason is None:
            return None

        evicted_name = self._champion_proposal.name
        promoted_name = self._shadow_proposal.name
        self._champion_mse = self._shadow_mse
        self._champion_errors = self._shadow_errors.copy()
        self._champion_q99 = self._shadow_q99
        self._champion_struct_bits = self._shadow_struct_bits
        self._champion_eval = self._shadow_eval
        self._champion_proposal = self._shadow_proposal
        event = {
            "cycle_idx": int(cycle_idx),
            "action": "evicted_eki_reverted_to_prior_independent_shadow",
            "evicted_proposal": evicted_name,
            "promoted_shadow": promoted_name,
            "reason": reason,
            "net_eki_adv_bits": round(float(net_eki_adv), 4),
            "worst_subgroup_regret": round(float(worst_reg), 4),
            "worst_subgroup": worst_lbl,
        }
        self.active_doubt_events.append(event)
        return event

    def evaluate_and_gate(
        self,
        proposal: PillarProposal,
        *,
        cycle_idx: int,
        require_beat_champion: bool = True,
    ) -> CandidateEvaluation:
        """Independently score a Tier-2/Tier-3 proposal on untouched `val_confirm`."""
        self.round_counter += 1
        n_tested = max(1, int(proposal.n_candidates_searched))
        self.cumulative_candidates_tested += n_tested

        pc = np.asarray(proposal.pred_confirm, dtype=np.float64).ravel()
        if pc.shape != self.y_confirm.shape:
            raise ValueError(f"Proposal {proposal.name!r} confirm shape {pc.shape} != {self.y_confirm.shape}")
        sc = None if proposal.sigma_confirm is None else np.asarray(proposal.sigma_confirm, dtype=np.float64).ravel()

        pred_obj = (
            Prediction(mean=pc, uncertainty=UncertaintyEstimate(total_std=sc))
            if sc is not None
            else pc
        )
        f45 = evaluate_predictor_f45(
            lambda _x, p=pred_obj: p,
            np.empty((len(self.y_confirm), 1), dtype=np.float64),
            self.y_confirm,
            cat_threshold=self.mission.catastrophic_threshold,
            groups=self.groups_confirm,
            familiar_mask=self.familiarity_mask_confirm,
        )
        confirm_mae = float(np.mean(np.abs(self.y_confirm - pc)))
        new_mse = float(np.mean((self.y_confirm - pc) ** 2))
        f45["mae"] = confirm_mae
        f45["mse"] = new_mse

        # Optional screen vs confirm gap
        screen_mae = None
        if self.y_screen is not None and proposal.pred_screen is not None:
            ps = np.asarray(proposal.pred_screen, dtype=np.float64).ravel()
            if ps.shape == self.y_screen.shape:
                screen_mae = float(np.mean(np.abs(self.y_screen - ps)))

        antisym_sum = None
        if proposal.pred_forward is not None and proposal.pred_reverse is not None:
            antisym_sum = (
                np.asarray(proposal.pred_forward, dtype=np.float64).ravel()
                + np.asarray(proposal.pred_reverse, dtype=np.float64).ravel()
            )
        shuffled_mae = None
        if proposal.pred_context_shuffled is not None:
            pshuf = np.asarray(proposal.pred_context_shuffled, dtype=np.float64).ravel()
            if pshuf.shape == self.y_confirm.shape:
                shuffled_mae = float(np.mean(np.abs(self.y_confirm - pshuf)))

        overfit = detect_overfitting_and_memorization(
            self.y_confirm,
            pc,
            y_std=sc,
            groups=self.groups_confirm,
            familiar_mask=self.familiarity_mask_confirm,
            cat_threshold=self.mission.catastrophic_threshold,
            val_screen_mae=screen_mae,
            val_confirm_mae=confirm_mae,
            wt_self_preds=proposal.pred_self_mutation,
            antisym_sum_preds=antisym_sum,
            shuffled_context_mae=shuffled_mae,
        )

        # Anytime Kraft selection tax + Two-Part MDL comparison against current champion
        n_conf = len(self.y_confirm)
        new_errors = self.y_confirm - pc
        cand_q99 = float(np.quantile(np.abs(new_errors), 0.99)) if len(new_errors) > 0 else 0.0
        f45["q99_abs_err"] = cand_q99

        ref_mse = self._champion_mse if require_beat_champion else self._baseline_mse
        ref_errors = self._champion_errors if require_beat_champion else self._baseline_errors
        ref_q99 = self._champion_q99 if require_beat_champion else self._baseline_q99
        ref_struct = self._champion_struct_bits if require_beat_champion else 0.0

        if self.mission.student_t_nu is not None and float(self.mission.student_t_nu) > 0.0:
            nu_t = float(self.mission.student_t_nu)
            raw_gain_bits = _student_t_residual_bits(ref_errors, nu=nu_t) - _student_t_residual_bits(new_errors, nu=nu_t)
        else:
            raw_gain_bits = _gaussian_residual_bits(ref_mse, n_conf) - _gaussian_residual_bits(new_mse, n_conf)
        sel_bits = float(kraft_selection_bits(n_tested, self.round_counter, alpha=self.mission.kraft_alpha))
        struct_delta = float(proposal.struct_bits) - float(ref_struct)
        # Positive structural complexity increase must be paid for; compression gets credit (bounded at 0 extra tax)
        effective_struct_tax = max(0.0, struct_delta)
        resistance_tax = self._eki_resistance_tax(proposal)
        net_mdl_gain_bits = raw_gain_bits - sel_bits - effective_struct_tax - resistance_tax

        rejection_reasons: List[str] = []

        # Gate 1: Immutable Kraft MDL confirmation gate (Lean Theorem 6!) + optional EKI resistance surcharge
        if net_mdl_gain_bits <= float(self.mission.min_confirm_gain_bits):
            rejection_reasons.append(
                f"kraft_mdl_rejected(net={net_mdl_gain_bits:.2f}b <= {self.mission.min_confirm_gain_bits:.2f}b; "
                f"raw={raw_gain_bits:.2f}b, sel={sel_bits:.2f}b, struct={effective_struct_tax:.2f}b, resist={resistance_tax:.2f}b)"
            )

        # Gate 1c: Prior-independent shadow dominance & Active Doubt worst-subgroup regression veto for EKI
        # Requires an actual fitted prior-independent first-principles shadow (`_shadow_proposal is not None`);
        # never compares y-quartiles against the trivial constant mean baseline (which artificially scores ~0 around y_bar).
        worst_reg_vs_shadow: Optional[float] = None
        worst_lbl_vs_shadow: Optional[str] = None
        if (
            (self.mission.maintain_prior_independent_shadow or self.mission.enable_active_doubt)
            and self._is_eki_proposal(proposal)
            and self._shadow_proposal is not None
        ):
            shadow_ref_name = self._shadow_proposal.name
            if new_mse >= self._shadow_mse - 1e-12:
                rejection_reasons.append(
                    f"prior_independent_shadow_veto(eki_mse={new_mse:.6f} >= shadow_mse={self._shadow_mse:.6f})"
                )
            worst_reg_vs_shadow, worst_lbl_vs_shadow = self._worst_subgroup_regret(new_errors, self._shadow_errors)
            if worst_reg_vs_shadow > float(self.mission.max_worst_group_regret_vs_shadow):
                rejection_reasons.append(
                    f"active_doubt_subgroup_veto({worst_lbl_vs_shadow}: regret={100.0 * worst_reg_vs_shadow:+.1f}% "
                    f"> {100.0 * self.mission.max_worst_group_regret_vs_shadow:.1f}% vs shadow {shadow_ref_name!r})"
                )
                self.active_doubt_events.append({
                    "cycle_idx": int(cycle_idx),
                    "action": "blocked_eki_subgroup_regression",
                    "proposal": proposal.name,
                    "shadow": shadow_ref_name,
                    "worst_subgroup": worst_lbl_vs_shadow,
                    "worst_subgroup_regret": round(float(worst_reg_vs_shadow), 4),
                })

        # Gate 1b: Optional tail-inflation veto (prevents mean-MSE gains that explode q99 tails!)
        if (
            self.mission.max_q99_degradation is not None
            and ref_q99 > 1e-9
            and cand_q99 > ref_q99 * (1.0 + float(self.mission.max_q99_degradation))
        ):
            rejection_reasons.append(
                f"tail_q99_veto(cand_q99={cand_q99:.4f} > {ref_q99 * (1.0 + float(self.mission.max_q99_degradation)):.4f})"
            )

        # Gate 2: Hard-blocked Overfit / Memorization / Symmetry flags
        flags = list(overfit.get("flags", []))
        hard_hits = [fl for fl in flags if fl in self.mission.hard_block_flags]
        if self.mission.require_zero_self_bias and "wt_self_mutation_bias" in flags and "wt_self_mutation_bias" not in hard_hits:
            hard_hits.append("wt_self_mutation_bias")
        if self.mission.require_antisymmetry and "antisymmetry_violation" in flags and "antisymmetry_violation" not in hard_hits:
            hard_hits.append("antisymmetry_violation")
        if hard_hits:
            rejection_reasons.append(f"overfit_hard_block({','.join(hard_hits)})")

        # Gate 3: Optional strict max-flag cap (allow champion to bootstrap if no clean champion exists yet?)
        if self.mission.max_overfit_flags is not None and len(flags) > int(self.mission.max_overfit_flags):
            if not hard_hits:
                rejection_reasons.append(f"overfit_flag_cap({len(flags)} > {self.mission.max_overfit_flags}: {','.join(flags)})")

        accepted = len(rejection_reasons) == 0
        y_var_conf = float(np.var(self.y_confirm))
        confirm_r2 = (
            float(f45["r2"])
            if "r2" in f45
            else (1.0 - new_mse / y_var_conf if y_var_conf > 1e-12 else 0.0)
        )
        prov_out = dict(proposal.provenance)
        if resistance_tax > 0.0:
            prov_out["eki_resistance_tax_bits"] = round(float(resistance_tax), 4)
        if worst_reg_vs_shadow is not None:
            prov_out["worst_subgroup_regret_vs_shadow"] = round(float(worst_reg_vs_shadow), 4)
            prov_out["worst_subgroup_label"] = worst_lbl_vs_shadow

        ev = CandidateEvaluation(
            proposal_name=proposal.name,
            role=proposal.role,
            cycle_idx=int(cycle_idx),
            accepted=accepted,
            confirm_mae=float(f45["mae"]),
            confirm_mse=new_mse,
            confirm_r2=confirm_r2,
            confirm_cat_resistance=float(f45.get("cat_resistance", 1.0)),
            confirm_det_auroc=float(f45.get("cat_detection_auroc", 0.5)),
            raw_gain_bits=float(raw_gain_bits),
            kraft_selection_bits=float(sel_bits),
            struct_bits_delta=float(struct_delta),
            net_mdl_gain_bits=float(net_mdl_gain_bits),
            overfit_verdict=str(overfit.get("verdict", "clean")),
            overfit_flags=flags,
            rejection_reasons=rejection_reasons,
            f45_metrics=dict(f45),
            overfit_report=dict(overfit),
            provenance=prov_out,
        )
        self.history.append(ev)

        # Update prior-independent (zero-EKI) shadow whenever a first-principles proposal improves confirm MSE.
        # Do NOT disable shadow tracking on shrinkage/suppression flags — otherwise Active Doubt loses its
        # zero-EKI reference and high-variance poisoned shortcuts could slip past Gate 1c!
        non_shrinkage_hard = [fl for fl in hard_hits if fl != "variant_effect_suppression"]
        if (
            (self.mission.maintain_prior_independent_shadow or self.mission.enable_active_doubt)
            and not self._is_eki_proposal(proposal)
            and not non_shrinkage_hard
            and new_mse < self._shadow_mse - 1e-12
        ):
            self._shadow_mse = new_mse
            self._shadow_errors = new_errors.copy()
            self._shadow_q99 = cand_q99
            self._shadow_struct_bits = float(proposal.struct_bits)
            self._shadow_eval = ev
            self._shadow_proposal = proposal

        if accepted:
            self._champion_mse = new_mse
            self._champion_errors = new_errors.copy()
            self._champion_q99 = cand_q99
            self._champion_struct_bits = float(proposal.struct_bits)
            self._champion_eval = ev
            self._champion_proposal = proposal
        return ev

    def evaluate_locked_vault(
        self,
        vault_name: str,
        X_test: np.ndarray,
        y_test: np.ndarray,
        *,
        groups_test: Optional[np.ndarray] = None,
        familiarity_mask_test: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Strictly read-only evaluation of the Tier-0-approved champion on an untouched test vault."""
        if self._champion_proposal is None or self._champion_proposal.predictor_fn is None:
            raise RuntimeError("No Tier-0-approved champion with a callable `predictor_fn` is available.")
        y_t = np.asarray(y_test, dtype=np.float64).ravel()
        p_t = np.asarray(self._champion_proposal.predictor_fn(X_test), dtype=np.float64).ravel()
        s_t = (
            None
            if self._champion_proposal.sigma_fn is None
            else np.asarray(self._champion_proposal.sigma_fn(X_test), dtype=np.float64).ravel()
        )
        pred_obj = (
            Prediction(mean=p_t, uncertainty=UncertaintyEstimate(total_std=s_t))
            if s_t is not None
            else p_t
        )
        f45 = evaluate_predictor_f45(
            lambda _x, p=pred_obj: p,
            np.empty((len(y_t), 1), dtype=np.float64),
            y_t,
            cat_threshold=self.mission.catastrophic_threshold,
            groups=groups_test,
            familiar_mask=familiarity_mask_test,
        )
        f45["mae"] = float(np.mean(np.abs(y_t - p_t)))
        f45["mse"] = float(np.mean((y_t - p_t) ** 2))
        overfit = detect_overfitting_and_memorization(
            y_t,
            p_t,
            y_std=s_t,
            groups=groups_test,
            familiar_mask=familiarity_mask_test,
            cat_threshold=self.mission.catastrophic_threshold,
        )
        return {
            "vault_name": vault_name,
            "champion_name": self._champion_proposal.name,
            "champion_role": self._champion_proposal.role,
            "f45": f45,
            "overfit_detector": overfit,
        }
