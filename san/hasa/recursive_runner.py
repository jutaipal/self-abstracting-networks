"""Budget-Matched Recursive H-ASA Runner & Matched-Catalogue Policy Arms (`san.hasa.recursive_runner`).

Provides a strictly fair, budget-matched execution harness where EVERY search policy arm
receives the **exact same catalogue of tools** (relevant tools + plausible distractors), the
**exact same action cost schedule**, the **exact same untouched confirmation gate (`Tier0Gatekeeper`)**,
and the **exact same locked independent evaluator** — isolating the causal effect of:
  - Access (`A0` restricted catalogue vs. `A` full catalogue)
  - Human hint (`A` vs. `B`, and `C` vs. `D`, plus shuffled/misleading hints)
  - Learned hierarchical directing (`A` vs. `C`, `B` vs. `D`, and `C` vs. `B`)
  - Learned Director vs. Fixed Heuristic vs. Random Routing vs. Flat Joint Refit All.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.session.engine import SANSession

from .director import (
    DIRECTOR_ACTION_SPACE,
    MissionExperience,
    SelfAbstractingDirector,
    extract_director_features,
)
from .gates import Tier0Gatekeeper, fit_convex_or_contrast_fusion
from .orchestrator import (
    ExternalEKIPillar,
    SymbolicASAWorker,
    _pred_mean,
    estimate_nonlinear_residual_rbb,
)
from .specialists import (
    FormulationSpecialist,
    MatchedDecoyRepresentationSpecialist,
    ParetoParentConsolidator,
    ParetoPortfolio,
)
from .types import CandidateEvaluation, MissionSpec, PillarProposal


DEFAULT_ACTION_COSTS: Dict[str, float] = {
    "stop": 0.0,
    "probe_decoy": 0.20,
    "local_rules": 1.00,
    "representation": 1.00,
    "formulation": 0.85,
    "consolidate": 0.50,
}


@dataclass
class TaskBundle:
    """Self-contained discovery mission with strictly separated train/screen/confirm/locked-test splits."""

    task_id: str
    family: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_screen: np.ndarray
    y_screen: np.ndarray
    X_confirm: np.ndarray
    y_confirm: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    catalogue: List[ExternalEKIPillar]
    groups_screen: Optional[np.ndarray] = None
    groups_confirm: Optional[np.ndarray] = None
    groups_test: Optional[np.ndarray] = None
    # Optional human hint: e.g., recommended action ("representation", "local_rules", "formulation", "stop")
    # and optional preferred source names (never exposed to neutral arms A or C!)
    human_hint_action: Optional[str] = None
    human_hint_sources: Optional[List[str]] = None
    symmetry_hook: Optional[Callable[[PillarProposal, np.ndarray, np.ndarray, np.ndarray], PillarProposal]] = None
    wt_self_bias_init: float = 0.0
    antisym_violation_init: float = 0.0


@dataclass
class EpisodeOutcome:
    """Frozen-evaluator outcome of running one policy arm on one `TaskBundle` under fixed budget."""

    task_id: str
    family: str
    arm: str
    test_mae: float
    test_mse: float
    test_r2: float
    test_cat_rate: float
    test_cat_resistance: float
    baseline_test_mae: float
    baseline_test_mse: float
    loss_reduction_mae: float
    net_utility: float                           # (baseline_test_mae - test_mae) - cost_weight * total_cost
    total_action_cost: float
    wall_seconds: float
    champion_name: str
    champion_struct_bits: float
    actions_taken: List[str] = field(default_factory=list)
    pareto_portfolio: Optional[Dict[str, Any]] = None
    experiences: List[MissionExperience] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "arm": self.arm,
            "test_mae": round(float(self.test_mae), 6),
            "test_mse": round(float(self.test_mse), 6),
            "test_r2": round(float(self.test_r2), 6),
            "test_cat_rate": round(float(self.test_cat_rate), 6),
            "test_cat_resistance": round(float(self.test_cat_resistance), 6),
            "baseline_test_mae": round(float(self.baseline_test_mae), 6),
            "loss_reduction_mae": round(float(self.loss_reduction_mae), 6),
            "net_utility": round(float(self.net_utility), 6),
            "total_action_cost": round(float(self.total_action_cost), 4),
            "wall_seconds": round(float(self.wall_seconds), 4),
            "champion_name": self.champion_name,
            "champion_struct_bits": round(float(self.champion_struct_bits), 2),
            "actions_taken": list(self.actions_taken),
            "pareto_portfolio": self.pareto_portfolio,
        }


def _fit_initial_linear_baseline(task: TaskBundle) -> PillarProposal:
    """Cheap zero-cost starting model (ridge linear on X_train) shared identically by ALL arms."""
    Xtr = np.atleast_2d(np.asarray(task.X_train, dtype=np.float64))
    ytr = np.asarray(task.y_train, dtype=np.float64).ravel()
    d = Xtr.shape[1]
    Xa = np.column_stack([np.ones(len(ytr)), Xtr])
    reg = np.eye(d + 1, dtype=np.float64) * 1.0
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ ytr)

    def _fn(X_in: np.ndarray, b=beta) -> np.ndarray:
        Xm = np.atleast_2d(np.asarray(X_in, dtype=np.float64))
        return b[0] + Xm @ b[1:]

    return PillarProposal(
        name="Init_Linear_X",
        role="2A_symbolic_asa",
        pred_screen=_fn(task.X_screen),
        pred_confirm=_fn(task.X_confirm),
        n_params=d + 1,
        struct_bits=float(2.0 * d),
        n_candidates_searched=1,
        predictor_fn=_fn,
        provenance={"source": "shared_init_linear"},
    )


def _evaluate_frozen_on_test(
    task: TaskBundle,
    proposal: PillarProposal,
    cat_threshold: float,
) -> Tuple[float, float, float, float, float]:
    y_te = np.asarray(task.y_test, dtype=np.float64).ravel()
    if proposal.predictor_fn is None:
        p_te = np.full_like(y_te, float(np.mean(task.y_train)))
    else:
        p_te = np.asarray(proposal.predictor_fn(task.X_test), dtype=np.float64).ravel()
    err = np.abs(y_te - p_te)
    mae = float(np.mean(err))
    mse = float(np.mean((y_te - p_te) ** 2))
    var_y = float(np.var(y_te))
    r2 = float(1.0 - mse / max(var_y, 1e-12))
    cat_rate = float(np.mean(err > float(cat_threshold)))
    return mae, mse, r2, cat_rate, float(1.0 - cat_rate)


def run_policy_arm(
    task: TaskBundle,
    *,
    arm: str,
    budget_units: float = 2.6,
    cost_weight: float = 0.08,
    cat_threshold: float = 2.0,
    director: Optional[SelfAbstractingDirector] = None,
    action_costs: Optional[Dict[str, float]] = None,
    hint_override_action: Optional[str] = None,
    hint_override_sources: Optional[List[str]] = None,
    collect_counterfactuals: bool = False,
    normalize_by_target_std: bool = False,
    seed: int = 42,
) -> EpisodeOutcome:
    """Execute one budget-matched policy arm on `task` and score frozen output on locked `X_test`.

    Supported arms (all use identical `budget_units`, `action_costs`, and `Tier0Gatekeeper`):
      - `"A0_restricted_flat"` : Access control — catalogue restricted to empty `[]` (X-only!).
      - `"A_flat_neutral"`     : Flat search over full catalogue, neutral brief (no hint).
      - `"B_flat_hint"`        : Flat search over full catalogue, with human hint.
      - `"C_hasa_neutral"`     : Hierarchical H-ASA frozen learned Director, NO hint!
      - `"D_hasa_hint"`        : Hierarchical H-ASA frozen learned Director, with human hint.
      - `"FixedHeuristic"`     : Fixed `r_BB` threshold baseline (Astra's explicit strawman!).
      - `"RandomRouting"`      : Uniform random feasible action selection under same budget.
      - `"JointRefitAll"`      : Flat all-catalogue ridge refit (all sources + X at once).
      - `"B_shuffled_hint"`    : Flat search with shuffled/misleading human hint.
      - `"D_shuffled_hint"`    : Hierarchical H-ASA with shuffled/misleading human hint.
    """
    t0 = time.perf_counter()
    costs = dict(DEFAULT_ACTION_COSTS if action_costs is None else action_costs)
    rng = np.random.default_rng(int(seed))

    # Access control arm A0 has NO external catalogue; ALL other arms share the EXACT SAME catalogue!
    cat = [] if arm == "A0_restricted_flat" else list(task.catalogue)

    mission = MissionSpec(
        mission_name=f"{task.task_id}_{arm}",
        objective="Minimize locked test MAE & catastrophic errors under fixed resource budget.",
        catastrophic_threshold=cat_threshold,
        kraft_alpha=0.05,
        max_overfit_flags=None,
        hard_block_flags=("variant_effect_suppression", "wt_self_mutation_bias", "antisymmetry_violation"),
    )
    gatekeeper = Tier0Gatekeeper(
        mission,
        task.y_confirm,
        groups_confirm=task.groups_confirm,
        y_screen=task.y_screen,
    )

    # Shared zero-cost initial linear model on X_train
    init_prop = _fit_initial_linear_baseline(task)
    init_ev = gatekeeper.evaluate_and_gate(init_prop, cycle_idx=0, require_beat_champion=False)
    # Ensure init_prop is always the starting fallback even on pure noise where R^2 ~ 0
    champ_prop: PillarProposal = init_prop
    champ_ev: CandidateEvaluation = init_ev
    if not init_ev.accepted:
        gatekeeper._champion_proposal = init_prop
        gatekeeper._champion_eval = init_ev
        gatekeeper._champion_mse = init_ev.confirm_mse
        gatekeeper._champion_struct_bits = init_prop.struct_bits

    base_te_mae, base_te_mse, *_ = _evaluate_frozen_on_test(task, init_prop, cat_threshold)
    gain_scale = max(float(np.std(task.y_screen)), 1e-6) if normalize_by_target_std else 1.0

    # Special flat baseline: JointRefitAll fits X + every catalogue source simultaneously (costs 1.5 units)
    if arm == "JointRefitAll":
        total_cost = min(budget_units, 1.50)
        actions_taken = ["joint_refit_all"]
        cols_sc = [init_prop.pred_screen] + [np.asarray(p.predictor_fn(task.X_screen), dtype=np.float64).ravel() for p in cat]
        cols_cf = [init_prop.pred_confirm] + [np.asarray(p.predictor_fn(task.X_confirm), dtype=np.float64).ravel() for p in cat]
        f_sc, f_cf, w_all, b0 = fit_convex_or_contrast_fusion(
            task.y_screen, cols_sc, cols_cf, mode="contrast_ridge", ridge_alpha=1e-2
        )
        fns = [init_prop.predictor_fn] + [p.predictor_fn for p in cat]

        def _jfn(X_in: np.ndarray, fl=fns, wv=w_all, bv=b0) -> np.ndarray:
            P = np.column_stack([np.asarray(fn(X_in), dtype=np.float64).ravel() for fn in fl])  # type: ignore[misc]
            return bv + P @ wv

        j_prop = PillarProposal(
            name="JointRefitAll",
            role="2B_parallel_eki_scout",
            pred_screen=f_sc,
            pred_confirm=f_cf,
            n_params=init_prop.n_params + sum(p.n_params for p in cat) + len(cat) + 1,
            struct_bits=init_prop.struct_bits + sum(p.struct_bits for p in cat) + 4.0 * len(cat),
            n_candidates_searched=max(1, len(cat) + 1),
            predictor_fn=_jfn,
        )
        ev_j = gatekeeper.evaluate_and_gate(j_prop, cycle_idx=1)
        final_prop = j_prop if ev_j.accepted else init_prop
        te_mae, te_mse, te_r2, te_cat, te_res = _evaluate_frozen_on_test(task, final_prop, cat_threshold)
        loss_red = base_te_mae - te_mae
        return EpisodeOutcome(
            task_id=task.task_id,
            family=task.family,
            arm=arm,
            test_mae=te_mae,
            test_mse=te_mse,
            test_r2=te_r2,
            test_cat_rate=te_cat,
            test_cat_resistance=te_res,
            baseline_test_mae=base_te_mae,
            baseline_test_mse=base_te_mse,
            loss_reduction_mae=loss_red,
            net_utility=loss_red - cost_weight * total_cost,
            total_action_cost=total_cost,
            wall_seconds=time.perf_counter() - t0,
            champion_name=final_prop.name,
            champion_struct_bits=final_prop.struct_bits,
            actions_taken=actions_taken,
        )

    # Specialists (all shared identically across arms!)
    rep_spec = MatchedDecoyRepresentationSpecialist(
        cat,
        probe_cost=costs["probe_decoy"],
        fit_cost=costs["representation"],
        seed=seed + 11,
    )
    form_spec = FormulationSpecialist(
        action_cost=costs["formulation"],
        symmetry_hook=task.symmetry_hook,
    )
    consolidator = ParetoParentConsolidator(action_cost=costs["consolidate"])

    # Resolve hint visibility strictly by arm!
    uses_hint = arm in ("B_flat_hint", "D_hasa_hint", "B_shuffled_hint", "D_shuffled_hint")
    eff_hint_action = hint_override_action if hint_override_action is not None else (task.human_hint_action if uses_hint else None)
    eff_hint_sources = hint_override_sources if hint_override_sources is not None else (task.human_hint_sources if uses_hint else None)

    rem_budget = float(budget_units)
    total_cost = 0.0
    actions_taken: List[str] = []
    accepted_specialists: List[PillarProposal] = [init_prop]
    local_tried = False
    probe_done = False
    rep_tried = False
    form_tried = False
    cons_tried = False
    best_decoy_gap = 0.0
    frac_decoy_passing = 0.0
    sym_viol_cur = max(abs(task.wt_self_bias_init), abs(task.antisym_violation_init))
    portfolio_out: Optional[ParetoPortfolio] = None
    experiences: List[MissionExperience] = []

    def _compute_diag() -> np.ndarray:
        p_tr = np.asarray(champ_prop.predictor_fn(task.X_train), dtype=np.float64).ravel() if champ_prop.predictor_fn else np.zeros_like(task.y_train)
        p_sc = np.asarray(champ_prop.pred_screen, dtype=np.float64).ravel()
        var_sc = float(np.var(task.y_screen))
        cur_r2 = float(1.0 - float(np.mean((task.y_screen - p_sc) ** 2)) / max(var_sc, 1e-12))
        rbb = estimate_nonlinear_residual_rbb(task.X_train, task.y_train - p_tr, task.X_screen, task.y_screen - p_sc)
        fdiag = form_spec.diagnose_formulation(
            task.y_screen,
            p_sc,
            groups_screen=task.groups_screen,
            wt_self_bias=sym_viol_cur,
            antisym_violation=sym_viol_cur,
        )
        hint_sig = 0.0
        if uses_hint and eff_hint_action is not None:
            hint_sig = 1.0 if eff_hint_action != "stop" else -1.0
        return extract_director_features(
            cur_r2=cur_r2,
            local_rbb_r2=rbb,
            decoy_probe_done=probe_done,
            best_decoy_gap=best_decoy_gap,
            frac_decoy_passing=frac_decoy_passing,
            symmetry_violation=fdiag["symmetry_violation_score"],
            group_bias_ratio=fdiag["group_bias_ratio"],
            suppression_gap=fdiag["suppression_gap"],
            n_accepted_specialists=len(accepted_specialists),
            remaining_budget_frac=rem_budget / max(budget_units, 1e-6),
            local_tried=local_tried,
            rep_tried=rep_tried,
            form_tried=form_tried,
            hint_signal=hint_sig,
        )

    def _feasible_actions() -> List[str]:
        feas = ["stop"]
        if not local_tried and rem_budget >= costs["local_rules"] - 1e-9:
            feas.append("local_rules")
        if cat and not probe_done and rem_budget >= costs["probe_decoy"] - 1e-9:
            feas.append("probe_decoy")
        if cat and not rep_tried and rem_budget >= costs["representation"] - 1e-9:
            feas.append("representation")
        if not form_tried and rem_budget >= costs["formulation"] - 1e-9:
            feas.append("formulation")
        if len(accepted_specialists) >= 2 and not cons_tried and rem_budget >= costs["consolidate"] - 1e-9:
            feas.append("consolidate")
        return feas

    def _execute_action(act: str, step_idx: int, *, use_hint_sources: bool = False) -> Tuple[float, bool]:
        """Run one specialist action, gate via Tier 0, and return `(realized_net_gain_confirm, accepted)`."""
        nonlocal champ_prop, champ_ev, local_tried, probe_done, rep_tried, form_tried, cons_tried
        nonlocal best_decoy_gap, frac_decoy_passing, sym_viol_cur, portfolio_out

        before_mae = float(champ_ev.confirm_mae)
        c_act = float(costs.get(act, 0.0))

        if act == "stop":
            return 0.0, False

        if act == "local_rules":
            local_tried = True
            sess = SANSession(
                task.X_train, task.y_train, task.X_screen, task.y_screen,
                strategy={"interaction_order": 2},
                kraft_alpha=0.05,
                seed=seed + step_idx,
            )
            worker = SymbolicASAWorker(sess, rounds_per_dispatch=3, name="Local_SAN_ASA")
            prop = worker.run(task.X_train, task.y_train, task.X_screen, task.y_screen, task.X_confirm, cycle_idx=step_idx)
            ev = gatekeeper.evaluate_and_gate(prop, cycle_idx=step_idx)
            if ev.accepted:
                champ_prop, champ_ev = prop, ev
                accepted_specialists.append(prop)
            else:
                # Keep as candidate for consolidation if it actually beat init on val_screen!
                if float(np.mean((task.y_screen - prop.pred_screen) ** 2)) < float(np.mean((task.y_screen - init_prop.pred_screen) ** 2)) * 0.95:
                    accepted_specialists.append(prop)
            gain = ((before_mae - float(champ_ev.confirm_mae)) / gain_scale) - cost_weight * c_act
            return gain, ev.accepted

        if act == "probe_decoy":
            probe_done = True
            resid_sc = task.y_screen - np.asarray(champ_prop.pred_screen, dtype=np.float64).ravel()
            fb = rep_spec.probe_catalogue(
                task.X_screen, resid_sc, cycle_idx=step_idx, groups_screen=task.groups_screen,
            )
            n_tot = max(1, len(fb.probe_results))
            n_pass = sum(1 for r in fb.probe_results if r.passed_decoy)
            best_decoy_gap = max(0.0, float(fb.probe_results[0].decoy_gap)) if fb.probe_results else 0.0
            frac_decoy_passing = float(n_pass / n_tot)
            # Intrinsic information value of probe is realized on the next step; immediate gain = -cost
            return -cost_weight * c_act, False

        if act == "representation":
            rep_tried = True
            pref = eff_hint_sources if use_hint_sources else None
            fb, _ = rep_spec.build_representation(
                task.X_screen,
                task.y_screen,
                task.X_confirm,
                cycle_idx=step_idx,
                anchor_proposal=champ_prop,
                preferred_source_names=pref,
                max_sources=3,
            )
            fb.proposals.sort(key=lambda p: float(np.mean((task.y_screen - p.pred_screen) ** 2)))
            any_acc = False
            for prop in fb.proposals:
                ev = gatekeeper.evaluate_and_gate(prop, cycle_idx=step_idx)
                if ev.accepted:
                    champ_prop, champ_ev = prop, ev
                    accepted_specialists.append(prop)
                    any_acc = True
            if not any_acc and fb.proposals:
                top_p = fb.proposals[0]
                if float(np.mean((task.y_screen - top_p.pred_screen) ** 2)) < float(np.mean((task.y_screen - init_prop.pred_screen) ** 2)) * 0.92:
                    accepted_specialists.append(top_p)
            gain = ((before_mae - float(champ_ev.confirm_mae)) / gain_scale) - cost_weight * c_act
            return gain, any_acc

        if act == "formulation":
            form_tried = True
            fb = form_spec.reformulate(
                champ_prop,
                task.X_screen,
                task.y_screen,
                task.X_confirm,
                cycle_idx=step_idx,
                groups_screen=task.groups_screen,
                groups_confirm=task.groups_confirm,
            )
            fb.proposals.sort(key=lambda p: float(np.mean((task.y_screen - p.pred_screen) ** 2)))
            any_acc = False
            for prop in fb.proposals:
                ev = gatekeeper.evaluate_and_gate(prop, cycle_idx=step_idx)
                if ev.accepted:
                    champ_prop, champ_ev = prop, ev
                    accepted_specialists.append(prop)
                    sym_viol_cur = 0.0
                    any_acc = True
            gain = ((before_mae - float(champ_ev.confirm_mae)) / gain_scale) - cost_weight * c_act
            return gain, any_acc

        if act == "consolidate":
            cons_tried = True
            evals, portfolio = consolidator.consolidate_and_ablate(
                accepted_specialists, task.y_screen, gatekeeper,
                cycle_idx=step_idx, groups_screen=task.groups_screen,
            )
            portfolio_out = portfolio
            any_acc = False
            for prop, ev in evals:
                if ev.accepted:
                    champ_prop, champ_ev = prop, ev
                    any_acc = True
            gain = ((before_mae - float(champ_ev.confirm_mae)) / gain_scale) - cost_weight * c_act
            return gain, any_acc

        return 0.0, False

    # Main budget-bounded decision loop
    for step_idx in range(1, 7):
        feas = _feasible_actions()
        if len(feas) <= 1:
            break
        D_cur = _compute_diag()

        # Choose action according to the policy arm
        if arm == "A0_restricted_flat":
            # Flat local-only search (no external catalogue)
            if "local_rules" in feas:
                act = "local_rules"
            elif "formulation" in feas:
                act = "formulation"
            else:
                act = "stop"

        elif arm == "A_flat_neutral":
            # Standard flat search over full catalogue: tries local_rules -> representation -> formulation (no learned routing!)
            if "local_rules" in feas:
                act = "local_rules"
            elif "representation" in feas:
                act = "representation"
            elif "formulation" in feas:
                act = "formulation"
            else:
                act = "stop"

        elif arm in ("B_flat_hint", "B_shuffled_hint"):
            # Flat search steered first by human hint (if feasible), then standard flat fallback
            if step_idx == 1 and eff_hint_action in feas:
                act = str(eff_hint_action)
            elif "local_rules" in feas:
                act = "local_rules"
            elif "representation" in feas:
                act = "representation"
            elif "formulation" in feas:
                act = "formulation"
            else:
                act = "stop"

        elif arm == "FixedHeuristic":
            # Fixed residual-threshold heuristic (Astra's explicit strawman: relies ONLY on X-based r_BB!)
            # Notice: CANNOT separate hidden-Z World 1 from pure-noise World 2 because it never runs decoy probe!
            rbb_val = float(D_cur[2])
            sym_val = float(D_cur[7])
            unexp = float(D_cur[1])
            if sym_val > 0.15 and "formulation" in feas:
                act = "formulation"
            elif rbb_val >= 0.05 and "local_rules" in feas:
                act = "local_rules"
            elif rbb_val < 0.035 and unexp > 0.15 and "representation" in feas:
                act = "representation"
            elif len(accepted_specialists) >= 2 and "consolidate" in feas:
                act = "consolidate"
            else:
                act = "stop"

        elif arm == "RandomRouting":
            act = str(feas[int(rng.integers(0, len(feas)))])

        elif arm in ("C_hasa_neutral", "D_hasa_hint", "D_shuffled_hint"):
            if director is None:
                raise ValueError(f"Arm {arm!r} requires a SelfAbstractingDirector.")
            # In C_hasa_neutral, hint_signal is strictly 0.0 (verified in _compute_diag)!
            # In D_hasa_hint / D_shuffled_hint, verify hint against diagnostics rather than blindly obeying!
            act, pred_vals = director.choose_action(D_cur, feasible_actions=feas)
            if arm in ("D_hasa_hint", "D_shuffled_hint") and step_idx == 1 and eff_hint_action in feas:
                # Only accept hint if Director's predicted value for the hinted action is not strongly negative
                # (allows recovery from misleading/shuffled hints while still benefiting from valid hints!)
                h_act = str(eff_hint_action)
                if h_act != "stop" and pred_vals.get(h_act, 0.0) >= -0.02:
                    act = h_act
                elif h_act == "stop" and pred_vals.get(act, 0.0) <= 0.04:
                    act = "stop"

        else:
            raise ValueError(f"Unknown arm={arm!r}")

        if act == "stop":
            actions_taken.append("stop")
            experiences.append(
                MissionExperience(
                    mission_id=task.task_id,
                    diagnostics=D_cur,
                    action="stop",
                    realized_net_gain=0.0,
                    action_cost=0.0,
                    source="human_hint" if (uses_hint and step_idx == 1) else "director",
                )
            )
            break

        c_act = float(costs[act])
        rem_budget -= c_act
        total_cost += c_act
        actions_taken.append(act)
        gain, _ = _execute_action(
            act,
            step_idx,
            use_hint_sources=(arm in ("B_flat_hint", "D_hasa_hint", "B_shuffled_hint", "D_shuffled_hint")),
        )
        experiences.append(
            MissionExperience(
                mission_id=task.task_id,
                diagnostics=D_cur,
                action=act,
                realized_net_gain=float(gain),
                action_cost=c_act,
                source="human_hint" if (uses_hint and step_idx == 1) else "director",
            )
        )

    # Frozen Independent Evaluator receives final champion model ONLY at the very end!
    te_mae, te_mse, te_r2, te_cat, te_res = _evaluate_frozen_on_test(task, champ_prop, cat_threshold)
    loss_red = base_te_mae - te_mae
    net_util = loss_red - cost_weight * total_cost

    return EpisodeOutcome(
        task_id=task.task_id,
        family=task.family,
        arm=arm,
        test_mae=te_mae,
        test_mse=te_mse,
        test_r2=te_r2,
        test_cat_rate=te_cat,
        test_cat_resistance=te_res,
        baseline_test_mae=base_te_mae,
        baseline_test_mse=base_te_mse,
        loss_reduction_mae=loss_red,
        net_utility=net_util,
        total_action_cost=total_cost,
        wall_seconds=time.perf_counter() - t0,
        champion_name=champ_prop.name,
        champion_struct_bits=champ_prop.struct_bits,
        actions_taken=actions_taken,
        pareto_portfolio=None if portfolio_out is None else portfolio_out.to_dict(),
        experiences=experiences,
    )


def collect_director_training_experience(
    train_tasks: Sequence[TaskBundle],
    *,
    budget_units: float = 2.6,
    cost_weight: float = 0.08,
    cat_threshold: float = 2.0,
    normalize_by_target_std: bool = False,
    seed: int = 2026,
) -> List[MissionExperience]:
    """Collect paired counterfactual & human-hint training experiences across training missions.

    Strictly uses ONLY `train_tasks` (never test tasks!) and evaluates gains strictly on
    held-out `val_confirm` (never `X_test`!), evaluating every feasible single action +
    probe-then-representation + local+rep-then-consolidate so the Director learns from
    BOTH human hints AND randomized alternatives!
    """
    experiences: List[MissionExperience] = []
    costs = dict(DEFAULT_ACTION_COSTS)

    for t_idx, task in enumerate(train_tasks):
        init_prop = _fit_initial_linear_baseline(task)
        base_cf_mae = float(np.mean(np.abs(task.y_confirm - init_prop.pred_confirm)))
        gain_scale = max(float(np.std(task.y_screen)), 1e-6) if normalize_by_target_std else 1.0

        # Compute pre-decision diagnostic state D0 (before any probe)
        p_tr = np.asarray(init_prop.predictor_fn(task.X_train), dtype=np.float64).ravel()  # type: ignore[misc]
        p_sc = np.asarray(init_prop.pred_screen, dtype=np.float64).ravel()
        var_sc = float(np.var(task.y_screen))
        cur_r2 = float(1.0 - float(np.mean((task.y_screen - p_sc) ** 2)) / max(var_sc, 1e-12))
        rbb0 = estimate_nonlinear_residual_rbb(task.X_train, task.y_train - p_tr, task.X_screen, task.y_screen - p_sc)
        form_spec = FormulationSpecialist(action_cost=costs["formulation"], symmetry_hook=task.symmetry_hook)
        fdiag0 = form_spec.diagnose_formulation(
            task.y_screen, p_sc, groups_screen=task.groups_screen,
            wt_self_bias=task.wt_self_bias_init, antisym_violation=task.antisym_violation_init,
        )

        D0 = extract_director_features(
            cur_r2=cur_r2,
            local_rbb_r2=rbb0,
            decoy_probe_done=False,
            best_decoy_gap=0.0,
            frac_decoy_passing=0.0,
            symmetry_violation=fdiag0["symmetry_violation_score"],
            group_bias_ratio=fdiag0["group_bias_ratio"],
            suppression_gap=fdiag0["suppression_gap"],
            n_accepted_specialists=1,
            remaining_budget_frac=1.0,
            local_tried=False,
            rep_tried=False,
            form_tried=False,
            hint_signal=0.0,
        )

        mission = MissionSpec(
            mission_name=f"train_cf_{task.task_id}",
            objective="Training counterfactual collection",
            catastrophic_threshold=cat_threshold,
            max_overfit_flags=None,
            hard_block_flags=("variant_effect_suppression", "wt_self_mutation_bias", "antisymmetry_violation"),
        )

        def _fresh_gk() -> Tier0Gatekeeper:
            g = Tier0Gatekeeper(mission, task.y_confirm, groups_confirm=task.groups_confirm, y_screen=task.y_screen)
            ev0 = g.evaluate_and_gate(init_prop, cycle_idx=0, require_beat_champion=False)
            g._champion_proposal = init_prop
            g._champion_eval = ev0
            g._champion_mse = ev0.confirm_mse
            g._champion_struct_bits = init_prop.struct_bits
            return g

        # Evaluate paired single-step counterfactuals on val_confirm ONLY (zero X_test leakage!)
        cf_gains: Dict[str, float] = {"stop": 0.0}

        # 1. local_rules counterfactual
        gk_loc = _fresh_gk()
        sess = SANSession(task.X_train, task.y_train, task.X_screen, task.y_screen, strategy={"interaction_order": 2}, seed=seed + t_idx)
        prop_loc = SymbolicASAWorker(sess, rounds_per_dispatch=3).run(
            task.X_train, task.y_train, task.X_screen, task.y_screen, task.X_confirm, cycle_idx=1
        )
        ev_loc = gk_loc.evaluate_and_gate(prop_loc, cycle_idx=1)
        loc_mae = ev_loc.confirm_mae if ev_loc.accepted else base_cf_mae
        cf_gains["local_rules"] = ((base_cf_mae - loc_mae) / gain_scale) - cost_weight * costs["local_rules"]

        # 2. formulation counterfactual
        gk_form = _fresh_gk()
        fb_f = form_spec.reformulate(init_prop, task.X_screen, task.y_screen, task.X_confirm, cycle_idx=1)
        best_f_mae = base_cf_mae
        for pf in fb_f.proposals:
            evf = gk_form.evaluate_and_gate(pf, cycle_idx=1)
            if evf.accepted and evf.confirm_mae < best_f_mae:
                best_f_mae = evf.confirm_mae
        cf_gains["formulation"] = ((base_cf_mae - best_f_mae) / gain_scale) - cost_weight * costs["formulation"]

        # 3a. Blind unprobed representation at D0 (fits raw catalogue without decoy screening!)
        rep_blind = MatchedDecoyRepresentationSpecialist(
            task.catalogue, probe_cost=costs["probe_decoy"], fit_cost=costs["representation"], seed=seed + t_idx
        )
        gk_blind = _fresh_gk()
        fb_blind, _ = rep_blind.build_representation(
            task.X_screen, task.y_screen, task.X_confirm, cycle_idx=1, anchor_proposal=init_prop
        )
        best_blind_mae = base_cf_mae
        for pr in fb_blind.proposals:
            evr = gk_blind.evaluate_and_gate(pr, cycle_idx=1)
            if evr.accepted and evr.confirm_mae < best_blind_mae:
                best_blind_mae = evr.confirm_mae
        cf_gains["representation"] = ((base_cf_mae - best_blind_mae) / gain_scale) - cost_weight * costs["representation"]

        # 3b. probe_decoy + post-probe decoy-filtered representation counterfactual!
        rep_spec = MatchedDecoyRepresentationSpecialist(
            task.catalogue, probe_cost=costs["probe_decoy"], fit_cost=costs["representation"], seed=seed + t_idx
        )
        fb_probe = rep_spec.probe_catalogue(
            task.X_screen, task.y_screen - p_sc, cycle_idx=1, groups_screen=task.groups_screen,
        )
        n_tot = max(1, len(fb_probe.probe_results))
        n_pass = sum(1 for r in fb_probe.probe_results if r.passed_decoy)
        best_gap = max(0.0, float(fb_probe.probe_results[0].decoy_gap)) if fb_probe.probe_results else 0.0

        gk_rep = _fresh_gk()
        fb_rep, _ = rep_spec.build_representation(task.X_screen, task.y_screen, task.X_confirm, cycle_idx=1, anchor_proposal=init_prop)
        best_r_mae = base_cf_mae
        best_rep_prop: Optional[PillarProposal] = None
        for pr in fb_rep.proposals:
            evr = gk_rep.evaluate_and_gate(pr, cycle_idx=1)
            if evr.accepted and evr.confirm_mae < best_r_mae:
                best_r_mae = evr.confirm_mae
                best_rep_prop = pr
        rep_gain_after_probe = ((base_cf_mae - best_r_mae) / gain_scale) - cost_weight * costs["representation"]
        # True information value of probing at D0:
        #   - On hidden-Z (n_pass > 0): enables clean follow-up representation -> max(0, rep_gain_after_probe) - probe_cost
        #   - On pure noise (n_pass == 0): saves wasting full representation cost, net = -probe_cost (small!)
        cf_gains["probe_decoy"] = max(0.0, rep_gain_after_probe) - cost_weight * costs["probe_decoy"]

        best_d0_act = max(cf_gains, key=lambda k: cf_gains[k])
        src_tag = "human_hint" if (task.human_hint_action is not None and task.human_hint_action == best_d0_act) else "explore"
        experiences.append(
            MissionExperience(
                mission_id=task.task_id,
                diagnostics=D0,
                action=best_d0_act,
                realized_net_gain=cf_gains[best_d0_act],
                action_cost=costs[best_d0_act],
                source=src_tag,
                counterfactual_gains=dict(cf_gains),
            )
        )

        # Log post-probe state D1 so the Director learns: high decoy_gap -> representation; low decoy_gap -> STOP!
        D1 = extract_director_features(
            cur_r2=cur_r2,
            local_rbb_r2=rbb0,
            decoy_probe_done=True,
            best_decoy_gap=best_gap,
            frac_decoy_passing=float(n_pass / n_tot),
            symmetry_violation=fdiag0["symmetry_violation_score"],
            group_bias_ratio=fdiag0["group_bias_ratio"],
            suppression_gap=fdiag0["suppression_gap"],
            n_accepted_specialists=1,
            remaining_budget_frac=(budget_units - costs["probe_decoy"]) / max(budget_units, 1e-6),
            local_tried=False,
            rep_tried=False,
            form_tried=False,
            hint_signal=0.0,
        )
        cf_d1 = {
            "stop": 0.0,
            "representation": rep_gain_after_probe,
            "local_rules": cf_gains["local_rules"],
            "formulation": cf_gains["formulation"],
        }
        best_d1_act = max(cf_d1, key=lambda k: cf_d1[k])
        experiences.append(
            MissionExperience(
                mission_id=f"{task.task_id}_postprobe",
                diagnostics=D1,
                action=best_d1_act,
                realized_net_gain=cf_d1[best_d1_act],
                action_cost=costs[best_d1_act],
                source="explore",
                counterfactual_gains=cf_d1,
            )
        )

        # Log post-local+rep state D2 so Director learns WHEN Parent Consolidation pays off vs. stop!
        if ev_loc.accepted and best_rep_prop is not None:
            gk_cons = _fresh_gk()
            ev_base_c = gk_cons.evaluate_and_gate(best_rep_prop, cycle_idx=1)
            mae_before_c = ev_base_c.confirm_mae if ev_base_c.accepted else min(loc_mae, best_r_mae)
            cons = ParetoParentConsolidator(action_cost=costs["consolidate"])
            evals_c, _ = cons.consolidate_and_ablate(
                [init_prop, prop_loc, best_rep_prop],
                task.y_screen,
                gk_cons,
                cycle_idx=2,
                groups_screen=task.groups_screen,
            )
            mae_after_c = mae_before_c
            for _, ec in evals_c:
                if ec.accepted and ec.confirm_mae < mae_after_c:
                    mae_after_c = ec.confirm_mae
            cons_gain = ((mae_before_c - mae_after_c) / gain_scale) - cost_weight * costs["consolidate"]
            D2 = extract_director_features(
                cur_r2=max(ev_loc.confirm_r2, ev_base_c.confirm_r2),
                local_rbb_r2=0.01,
                decoy_probe_done=True,
                best_decoy_gap=best_gap,
                frac_decoy_passing=float(n_pass / n_tot),
                symmetry_violation=0.0,
                group_bias_ratio=0.0,
                suppression_gap=0.0,
                n_accepted_specialists=3,
                remaining_budget_frac=max(0.0, (budget_units - 2.0) / max(budget_units, 1e-6)),
                local_tried=True,
                rep_tried=True,
                form_tried=False,
                hint_signal=0.0,
            )
            cf_d2 = {"stop": 0.0, "consolidate": cons_gain}
            best_d2 = "consolidate" if cons_gain > 0.0 else "stop"
            experiences.append(
                MissionExperience(
                    mission_id=f"{task.task_id}_postboth",
                    diagnostics=D2,
                    action=best_d2,
                    realized_net_gain=cf_d2[best_d2],
                    action_cost=costs[best_d2],
                    source="explore",
                    counterfactual_gains=cf_d2,
                )
            )

    return experiences
