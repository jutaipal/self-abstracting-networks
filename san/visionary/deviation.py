"""Advice-Deviation Ladder, `VisionaryAdviser`, and `AdviceDeviationAdviser` (`san.visionary.deviation`).

Provides two complementary anti-centroid / anti-slop mechanisms built cleanly on top of
`san.visionary` and `san.advisers.protocol` (pure stdlib + NumPy, zero Torch/SciPy):

  1. **`run_advice_deviation_ladder(...)`** (continuous / vector-space level):
     Tests ANY directional advice through a light 4-stage ladder with exact stage-split
     Kraft FWER conservation (`sum_k w_k = 1`, total FWER <= alpha even with early stop):
       - Stage 0 (`follow`, w=0.50): exact advice `+u_adv` (light default: 2 probes),
       - Stage 1 (`perturbed`, w=0.25): advice with controlled error (vMF cone around `+u_adv`),
       - Stage 2 (`orthogonal` 90° + `reverse` 180°, w=0.15): catches inverted bias AND avoids
         Stage-12 1D caricature by testing both `-u_adv` and `90°` orthogonal escapes,
       - Stage 3 (`out_of_advice`, w=0.10): Warp-11 sparse beyond-horizon jumps strictly
         DISJOINT from the advised support (`S ∩ supp(u_adv) = empty`) — a direct slop test!

     Light default: `deviation_mode="lazy_on_stall"` runs Stage 0 FIRST and stops immediately
     if Stage 0 clears the Kraft gate (zero wasted compute or extra multiplicity tax on good
     advice). Set `deviation_mode="audit"` to always run matched counter-probes (catching
     "+1 bit local-minimum slop"), or `"off"` for verbatim advice only.

  2. **`VisionaryAdviser` & `AdviceDeviationAdviser`** (declarative `san.advisers.Adviser` level):
     - `VisionaryAdviser`: lets you ask visionary creativity where to go inside `SANSession` /
       `CompositeAdviser` (or directly via `ask_where_to_go(...)`), with an optional pluggable
       `direction_fn` hook for future visionary-creativity engines.
     - `AdviceDeviationAdviser`: wraps ANY `Adviser` (`LLMAdviser`, `HumanAdviser`, `Optuna`,
       `Composite`) to emit safe, `validate_advice_safety`-compliant `perturbed`, `reverse`,
       `orthogonal`, and `out_of_advice` counter-proposals (light `lazy_on_stall` default) and
       track each adviser's empirical `slop_rate`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from san.advisers.protocol import (
    Advice,
    AdviceAction,
    AdviserBudget,
    AdviserCapabilities,
    Question,
    VALID_FEATURE_KINDS,
    validate_advice_safety,
)
from san.core.types import Provenance, RevisionRecord
from san.guards.kraft import kraft_weight
from .field import PriorEffortField
from .solver import (
    VisionaryDestructor,
    VisionaryEscapeSolver,
    VisionaryJump,
    sample_beyond_horizon_radius,
    sample_vmf_sphere,
)

VALID_DEVIATION_MODES = frozenset({"off", "lazy_on_stall", "audit"})

# Exact Kraft weight allocation across the 4 stages (sums strictly to 1.0 -> anytime FWER <= alpha!)
_STAGE_KRAFT_WEIGHTS: Dict[str, float] = {
    "follow": 0.50,
    "perturbed": 0.25,
    "orth_rev": 0.15,
    "out_of_advice": 0.10,
}

# Declarative feature-kind polarity/structural reversals & local perturbations
_FEATURE_KIND_REVERSE: Dict[str, str] = {
    "corr_sum": "corr_diff",
    "corr_diff": "corr_sum",
    "pos_part_prod": "neg_part_prod",
    "neg_part_prod": "pos_part_prod",
    "pair_prod": "xor2",
    "xor2": "pair_prod",
    "pair_and": "abs_diff",
    "abs_diff": "pair_and",
    "linear": "square",
    "square": "threshold",
    "threshold": "linear",
}

_FEATURE_KIND_PERTURB: Dict[str, str] = {
    "pair_prod": "pair_and",
    "pair_and": "pair_prod",
    "corr_sum": "pair_prod",
    "corr_diff": "abs_diff",
    "abs_diff": "corr_diff",
    "xor2": "abs_diff",
    "linear": "threshold",
    "square": "linear",
    "threshold": "square",
    "pos_part_prod": "pair_prod",
    "neg_part_prod": "pair_prod",
}


@dataclass
class DeviationReport:
    """Structured outcome of `run_advice_deviation_ladder(...)`."""

    accepted: bool
    deviation_mode: str
    winning_stage: Optional[str]       # "follow"|"perturbed"|"orthogonal"|"reverse"|"out_of_advice"|None
    slop_verdict: str                  # "advice_confirmed"|"advice_repaired"|"advice_inverted_or_orth"|"advice_was_slop"|"all_null"
    z_start: np.ndarray
    z_result: np.ndarray
    base_score_bits: float
    best_score_bits: float
    delta_bits: float
    n_evaluated: int
    stages_executed: List[str] = field(default_factory=list)
    stage_best_delta_bits: Dict[str, float] = field(default_factory=dict)
    stage_required_bits: Dict[str, float] = field(default_factory=dict)
    best_jump: Optional[VisionaryJump] = None
    jumps: List[VisionaryJump] = field(default_factory=list)
    revision_record: Optional[RevisionRecord] = None
    provenance: Provenance = field(
        default_factory=lambda: Provenance(
            origin="san.visionary.run_advice_deviation_ladder",
            op="advice_deviation_ladder",
        )
    )


def _stage_required_bits(
    destructor: VisionaryDestructor,
    stage_key: str,
    n_stage_evals: int,
    round_idx: int,
    *,
    single_stage: bool = False,
) -> float:
    """Exact Kraft threshold for stage `stage_key` conserving union-bound FWER <= alpha."""
    m = max(1, int(n_stage_evals))
    w_stage = 1.0 if single_stage else _STAGE_KRAFT_WEIGHTS[stage_key]
    if destructor.kraft_mode == "selection_only":
        return destructor.tau_base_bits + math.log2(float(m + 1) / max(w_stage, 1e-12))
    return destructor.tau_base_bits + math.log2(
        float(m) / max(destructor.alpha * kraft_weight(round_idx) * w_stage, 1e-12)
    )


def _eval_single_jump(
    *,
    jump_id: int,
    mode: str,
    dims: Tuple[int, ...],
    d_full: np.ndarray,
    kappa: float,
    z0_raw: np.ndarray,
    z0_std: np.ndarray,
    base_score: float,
    pf: PriorEffortField,
    v_sell: np.ndarray,
    score_fn: Callable[[np.ndarray], float],
    local_refine_fn: Optional[Callable[..., np.ndarray]],
    destructor: VisionaryDestructor,
    h_solver: float,
    clear_factor: float,
    r_max: float,
    max_escalations: int,
    rng: np.random.Generator,
    enforce_anti_sellout: bool = True,
) -> Tuple[VisionaryJump, int]:
    """Execute one beyond-horizon jump + local refinement + basin-escape escalation."""
    dn = float(np.linalg.norm(d_full))
    if dn <= 1e-12:
        jp = VisionaryJump(
            jump_id=jump_id, warp_mode=mode, active_dims=dims, kappa=kappa,
            horizon_min=0.0, radius_std=0.0, escalations=0,
            sellout_cos_init=0.0, sellout_cos_refined=0.0,
            escaped_basin=False, coherence_ok=False, sellout_ok=False,
            score_bits=base_score, delta_bits=0.0,
            z_landed=z0_raw.copy(), z_refined=z0_raw.copy(),
            reject_reason="degenerate_direction",
        )
        return jp, 0

    d_u = d_full / dn
    sell_cos_init = float(np.dot(d_u, v_sell))
    h_prior_d = pf.prior_horizon(z0_raw, d_u)
    r_min = max(clear_factor * max(h_solver, h_prior_d), 0.5)
    r_hi = max(r_max, r_min * 1.5)
    radius = sample_beyond_horizon_radius(r_min, r_hi, rng, mode="log_uniform")

    def _refine(zl: np.ndarray) -> np.ndarray:
        if local_refine_fn is None:
            return zl.copy()
        try:
            out = local_refine_fn(zl, dims)
        except TypeError:
            out = local_refine_fn(zl)
        return np.asarray(out, dtype=np.float64).ravel()

    esc = 0
    z_landed = pf.from_std(z0_std + radius * d_u, anchor_raw=z0_raw)
    z_ref = _refine(z_landed)
    evals = 1
    disp_std = pf.to_std(z_ref) - z0_std
    disp_norm = float(np.linalg.norm(disp_std * pf.active_mask_))
    escaped = disp_norm > h_solver

    while (not escaped) and (esc < max_escalations) and (radius < r_hi - 1e-9):
        esc += 1
        radius = min(2.0 * radius, r_hi)
        z_landed = pf.from_std(z0_std + radius * d_u, anchor_raw=z0_raw)
        z_ref = _refine(z_landed)
        evals += 1
        disp_std = pf.to_std(z_ref) - z0_std
        disp_norm = float(np.linalg.norm(disp_std * pf.active_mask_))
        escaped = disp_norm > h_solver

    sell_cos_ref = float(np.dot((disp_std * pf.active_mask_) / disp_norm, v_sell)) if disp_norm > 1e-12 else 0.0
    sell_ok = (abs(sell_cos_ref) <= destructor.max_sellout_cos) if enforce_anti_sellout else True
    coh_ok = destructor.check_coherence(z_ref)

    sc = float(score_fn(z_ref)) if (escaped and sell_ok and coh_ok) else base_score
    delta = sc - base_score

    reject_reason: Optional[str] = None
    if not escaped:
        reject_reason = "snapped_back_inside_horizon"
    elif not sell_ok:
        reject_reason = "sellout_collinear"
    elif not coh_ok:
        reject_reason = "failed_coherence_antifog"

    jp = VisionaryJump(
        jump_id=jump_id,
        warp_mode=mode,
        active_dims=dims,
        kappa=kappa,
        horizon_min=r_min,
        radius_std=radius,
        escalations=esc,
        sellout_cos_init=sell_cos_init,
        sellout_cos_refined=sell_cos_ref,
        escaped_basin=escaped,
        coherence_ok=coh_ok,
        sellout_ok=sell_ok,
        score_bits=sc,
        delta_bits=delta,
        z_landed=z_landed,
        z_refined=z_ref,
        reject_reason=reject_reason,
    )
    return jp, evals


def run_advice_deviation_ladder(
    z0: Any,
    advised_direction: Any,
    score_fn: Callable[[np.ndarray], float],
    field: Any,
    *,
    local_refine_fn: Optional[Callable[..., np.ndarray]] = None,
    deviation_mode: str = "lazy_on_stall",
    n_follow: int = 2,
    n_perturbed: int = 4,
    n_orth_rev: int = 4,
    n_out_of_advice: int = 6,
    perturb_kappa: float = 2.5,
    k_dims: Sequence[int] = (1, 2),
    solver_horizon: float = 1.0,
    clear_factor: float = 1.25,
    r_max: float = 8.0,
    max_escalations: int = 1,
    destructor: Optional[VisionaryDestructor] = None,
    round_idx: int = 1,
    confounder_cols: Optional[Sequence[int]] = None,
    salience_weights: Optional[Any] = None,
    seed: int = 0,
) -> DeviationReport:
    """Run the light 4-stage Advice-Deviation Ladder around any directional advice `u_adv`.

    Default (`deviation_mode="lazy_on_stall"`):
      - Tries Stage 0 (`follow`) FIRST with only `n_follow=2` probes.
      - Stops immediately if `follow` clears the Kraft gate (zero wasted compute on good advice).
      - Only escalates to Stage 1 (`perturbed`), Stage 2 (`orthogonal` + `reverse`), and Stage 3
        (`out_of_advice` disjoint Warp 11) if prior stages fail to clear the gate.
    """
    if deviation_mode not in VALID_DEVIATION_MODES:
        raise ValueError(
            f"Unknown deviation_mode={deviation_mode!r}; expected one of {sorted(VALID_DEVIATION_MODES)}"
        )

    rng = np.random.default_rng(int(seed))
    dest = destructor if destructor is not None else VisionaryDestructor()
    z0_raw = np.asarray(z0, dtype=np.float64).ravel()
    if isinstance(field, PriorEffortField):
        pf = field
        if not pf.is_fitted_:
            raise RuntimeError("Passed PriorEffortField is not fitted.")
    else:
        pf = PriorEffortField().fit(
            field, salience_weights=salience_weights, confounder_cols=confounder_cols,
        )

    if len(z0_raw) != pf.dim_:
        raise ValueError(f"z0 dim {len(z0_raw)} != field dim {pf.dim_}")

    adv_raw = np.asarray(advised_direction, dtype=np.float64).ravel()
    if len(adv_raw) != pf.dim_:
        raise ValueError(f"advised_direction dim {len(adv_raw)} != field dim {pf.dim_}")

    base_score = float(score_fn(z0_raw))
    z0_std = pf.to_std(z0_raw)
    v_sell = pf.sellout_direction(z0_raw)
    h_solver = max(0.0, float(solver_horizon))

    # Standardized advised direction & its sparse active support
    u_adv = np.where(pf.active_mask_, adv_raw / pf.sd_, 0.0)
    un = float(np.linalg.norm(u_adv))
    if un > 1e-12:
        u_adv = u_adv / un
    active_idx = np.where(pf.active_mask_)[0]
    adv_support = tuple(
        int(i) for i in active_idx if abs(float(u_adv[i])) >= 0.10 * float(np.max(np.abs(u_adv)) + 1e-12)
    )
    if not adv_support and len(active_idx) > 0:
        adv_support = (int(active_idx[0]),)
    adv_support_set = set(adv_support)
    disjoint_idx = np.array([int(i) for i in active_idx if int(i) not in adv_support_set], dtype=np.int64)

    all_jumps: List[VisionaryJump] = []
    stages_executed: List[str] = []
    stage_best_delta: Dict[str, float] = {}
    stage_req_bits: Dict[str, float] = {}
    total_evals = 0
    jump_counter = 0

    best_accepted: Optional[VisionaryJump] = None
    winning_stage: Optional[str] = None

    def _run_stage(
        stage_key: str,
        proposals: List[Tuple[str, Tuple[int, ...], np.ndarray, float, bool]],
        *,
        single_stage: bool = False,
    ) -> Optional[VisionaryJump]:
        nonlocal total_evals, jump_counter
        stages_executed.append(stage_key)
        st_jumps: List[VisionaryJump] = []
        st_evals = 0
        for mode_label, dims, d_vec, kap, enf_sell in proposals:
            jp, ev = _eval_single_jump(
                jump_id=jump_counter, mode=mode_label, dims=dims, d_full=d_vec, kappa=kap,
                z0_raw=z0_raw, z0_std=z0_std, base_score=base_score, pf=pf, v_sell=v_sell,
                score_fn=score_fn, local_refine_fn=local_refine_fn, destructor=dest,
                h_solver=h_solver, clear_factor=clear_factor, r_max=r_max,
                max_escalations=max_escalations, rng=rng, enforce_anti_sellout=enf_sell,
            )
            jump_counter += 1
            st_evals += ev
            st_jumps.append(jp)
            all_jumps.append(jp)

        total_evals += st_evals
        req = _stage_required_bits(dest, stage_key, max(1, st_evals), round_idx, single_stage=single_stage)
        stage_req_bits[stage_key] = req
        valid_deltas = [jp.delta_bits for jp in st_jumps if jp.escaped_basin and jp.coherence_ok and jp.sellout_ok]
        stage_best_delta[stage_key] = max(valid_deltas) if valid_deltas else 0.0

        winner: Optional[VisionaryJump] = None
        for jp in st_jumps:
            if jp.escaped_basin and jp.coherence_ok and jp.sellout_ok and jp.delta_bits > req:
                if winner is None or jp.delta_bits > winner.delta_bits:
                    winner = jp
        return winner

    # --- Stage 0: FOLLOW exact advice ---
    follow_props: List[Tuple[str, Tuple[int, ...], np.ndarray, float, bool]] = []
    if un > 1e-12:
        for _ in range(max(1, int(n_follow))):
            follow_props.append(("follow", adv_support, u_adv.copy(), float("inf"), False))
    w0 = _run_stage("follow", follow_props, single_stage=(deviation_mode == "off"))
    if w0 is not None:
        best_accepted = w0
        winning_stage = "follow"

    if deviation_mode == "off" or (deviation_mode == "lazy_on_stall" and best_accepted is not None):
        return _finalize_deviation_report(
            deviation_mode=deviation_mode, best_accepted=best_accepted, winning_stage=winning_stage,
            z0_raw=z0_raw, base_score=base_score, total_evals=total_evals,
            stages_executed=stages_executed, stage_best_delta=stage_best_delta,
            stage_req_bits=stage_req_bits, all_jumps=all_jumps, round_idx=round_idx,
        )

    # --- Stage 1: PERTURBED (advice with controlled error / vague cone) ---
    pert_props: List[Tuple[str, Tuple[int, ...], np.ndarray, float, bool]] = []
    if un > 1e-12 and len(active_idx) >= 2:
        # Ensure perturbed subspace has >= 2 dimensions so angular perturbation is nontrivial
        base_dims = list(adv_support)
        if len(base_dims) == 1 and len(disjoint_idx) > 0:
            # Pair advised dim with a high road-weight partner dim
            rw_d = pf.road_weights_[disjoint_idx]
            rw_d = rw_d / max(float(np.sum(rw_d)), 1e-12)
            for _ in range(max(1, int(n_perturbed))):
                extra = int(rng.choice(disjoint_idx, p=rw_d))
                dims_p = tuple(sorted((base_dims[0], extra)))
                d_sub = sample_vmf_sphere(u_adv[list(dims_p)], perturb_kappa, rng)
                d_vec = np.zeros(pf.dim_, dtype=np.float64)
                d_vec[list(dims_p)] = d_sub
                pert_props.append(("perturbed", dims_p, d_vec, float(perturb_kappa), True))
        else:
            dims_p = tuple(sorted(base_dims[: max(2, min(4, len(base_dims)))]))
            mu_sub = u_adv[list(dims_p)]
            for _ in range(max(1, int(n_perturbed))):
                d_sub = sample_vmf_sphere(mu_sub, perturb_kappa, rng)
                d_vec = np.zeros(pf.dim_, dtype=np.float64)
                d_vec[list(dims_p)] = d_sub
                pert_props.append(("perturbed", dims_p, d_vec, float(perturb_kappa), True))
    w1 = _run_stage("perturbed", pert_props)
    if w1 is not None and (best_accepted is None or w1.delta_bits > best_accepted.delta_bits):
        best_accepted = w1
        winning_stage = "perturbed"

    if deviation_mode == "lazy_on_stall" and best_accepted is not None:
        return _finalize_deviation_report(
            deviation_mode=deviation_mode, best_accepted=best_accepted, winning_stage=winning_stage,
            z0_raw=z0_raw, base_score=base_score, total_evals=total_evals,
            stages_executed=stages_executed, stage_best_delta=stage_best_delta,
            stage_req_bits=stage_req_bits, all_jumps=all_jumps, round_idx=round_idx,
        )

    # --- Stage 2: ORTHOGONAL (90 deg) + REVERSE (180 deg) ---
    orth_rev_props: List[Tuple[str, Tuple[int, ...], np.ndarray, float, bool]] = []
    n_or = max(2, int(n_orth_rev))
    n_rev = n_or // 2
    n_orth = n_or - n_rev
    if un > 1e-12:
        for _ in range(n_rev):
            orth_rev_props.append(("reverse", adv_support, -u_adv.copy(), float("inf"), True))
        # Orthogonal 90-degree probes inside advised support (if >=2 dims) or advised + 1 road dim
        for _ in range(n_orth):
            if len(adv_support) >= 2:
                dims_o = adv_support[: min(3, len(adv_support))]
            elif len(disjoint_idx) > 0:
                rw_d = pf.road_weights_[disjoint_idx]
                rw_d = rw_d / max(float(np.sum(rw_d)), 1e-12)
                dims_o = tuple(sorted((adv_support[0], int(rng.choice(disjoint_idx, p=rw_d)))))
            else:
                dims_o = adv_support
            g = rng.standard_normal(len(dims_o))
            d_vec = np.zeros(pf.dim_, dtype=np.float64)
            d_vec[list(dims_o)] = g
            # Project strictly orthogonal to u_adv (90 degrees!)
            u_sub = np.zeros(pf.dim_, dtype=np.float64)
            u_sub[list(dims_o)] = u_adv[list(dims_o)]
            usn = float(np.linalg.norm(u_sub))
            if usn > 1e-12:
                u_sub /= usn
                d_vec = d_vec - float(np.dot(d_vec, u_sub)) * u_sub
            d_vec = pf.orthogonalize_against_sellout(d_vec, v_sell, active_dims=dims_o)
            if float(np.linalg.norm(d_vec)) > 1e-12:
                orth_rev_props.append(("orthogonal", dims_o, d_vec, 0.0, True))
    w2 = _run_stage("orth_rev", orth_rev_props)
    if w2 is not None and (best_accepted is None or w2.delta_bits > best_accepted.delta_bits):
        best_accepted = w2
        winning_stage = w2.warp_mode  # "reverse" or "orthogonal"

    if deviation_mode == "lazy_on_stall" and best_accepted is not None:
        return _finalize_deviation_report(
            deviation_mode=deviation_mode, best_accepted=best_accepted, winning_stage=winning_stage,
            z0_raw=z0_raw, base_score=base_score, total_evals=total_evals,
            stages_executed=stages_executed, stage_best_delta=stage_best_delta,
            stage_req_bits=stage_req_bits, all_jumps=all_jumps, round_idx=round_idx,
        )

    # --- Stage 3: OUT_OF_ADVICE (Warp-11 strictly disjoint from advised support!) ---
    out_props: List[Tuple[str, Tuple[int, ...], np.ndarray, float, bool]] = []
    pool_idx = disjoint_idx if len(disjoint_idx) > 0 else active_idx
    if len(pool_idx) > 0:
        rw_p = pf.road_weights_[pool_idx]
        rw_sum = float(np.sum(rw_p))
        rw_p = (rw_p / rw_sum) if rw_sum > 1e-12 else np.full(len(pool_idx), 1.0 / float(len(pool_idx)))
        kd = tuple(sorted({max(1, int(k)) for k in k_dims})) or (1, 2)
        for j in range(max(1, int(n_out_of_advice))):
            s_pick = min(kd[j % len(kd)], len(pool_idx))
            dims_w = tuple(sorted(int(i) for i in rng.choice(pool_idx, size=s_pick, replace=False, p=rw_p)))
            d_sub = sample_vmf_sphere(np.ones(s_pick), 0.0, rng)
            d_vec = np.zeros(pf.dim_, dtype=np.float64)
            d_vec[list(dims_w)] = d_sub
            d_vec = pf.orthogonalize_against_sellout(d_vec, v_sell, active_dims=dims_w)
            out_props.append(("out_of_advice", dims_w, d_vec, 0.0, True))
    w3 = _run_stage("out_of_advice", out_props)
    if w3 is not None and (best_accepted is None or w3.delta_bits > best_accepted.delta_bits):
        best_accepted = w3
        winning_stage = "out_of_advice"

    return _finalize_deviation_report(
        deviation_mode=deviation_mode, best_accepted=best_accepted, winning_stage=winning_stage,
        z0_raw=z0_raw, base_score=base_score, total_evals=total_evals,
        stages_executed=stages_executed, stage_best_delta=stage_best_delta,
        stage_req_bits=stage_req_bits, all_jumps=all_jumps, round_idx=round_idx,
    )


def _finalize_deviation_report(
    *,
    deviation_mode: str,
    best_accepted: Optional[VisionaryJump],
    winning_stage: Optional[str],
    z0_raw: np.ndarray,
    base_score: float,
    total_evals: int,
    stages_executed: List[str],
    stage_best_delta: Dict[str, float],
    stage_req_bits: Dict[str, float],
    all_jumps: List[VisionaryJump],
    round_idx: int,
) -> DeviationReport:
    accepted = best_accepted is not None
    if not accepted:
        verdict = "all_null"
    elif winning_stage == "follow":
        verdict = "advice_confirmed"
    elif winning_stage == "perturbed":
        verdict = "advice_repaired"
    elif winning_stage in ("reverse", "orthogonal"):
        verdict = "advice_inverted_or_orth"
    else:
        verdict = "advice_was_slop"

    z_out = best_accepted.z_refined.copy() if accepted and best_accepted is not None else z0_raw.copy()
    best_sc = best_accepted.score_bits if accepted and best_accepted is not None else base_score
    best_delta = best_accepted.delta_bits if accepted and best_accepted is not None else 0.0

    rec = RevisionRecord(
        step=int(round_idx),
        op=(f"advice_ladder_{winning_stage}" if accepted else "advice_ladder_rollback"),
        accepted=accepted,
        delta_mdl_bits=(-best_delta if accepted else 0.0),
        gate_name="kraft_advice_deviation_ladder",
        reason=(
            f"verdict={verdict} stage={winning_stage} +{best_delta:.2f}b "
            f"(stages_run={stages_executed}, evals={total_evals})"
        ),
        extra={
            "deviation_mode": deviation_mode,
            "slop_verdict": verdict,
            "winning_stage": winning_stage,
            "stages_executed": list(stages_executed),
            "n_evaluated": int(total_evals),
        },
    )
    return DeviationReport(
        accepted=accepted,
        deviation_mode=deviation_mode,
        winning_stage=winning_stage,
        slop_verdict=verdict,
        z_start=z0_raw.copy(),
        z_result=z_out,
        base_score_bits=base_score,
        best_score_bits=best_sc,
        delta_bits=best_delta,
        n_evaluated=total_evals,
        stages_executed=stages_executed,
        stage_best_delta_bits=stage_best_delta,
        stage_required_bits=stage_req_bits,
        best_jump=best_accepted,
        jumps=all_jumps,
        revision_record=rec,
    )


# ---------------------------------------------------------------------------
# Ask Visionary Creativity Where to Go: `VisionaryAdviser` (`san.advisers.Adviser`)
# ---------------------------------------------------------------------------
class VisionaryAdviser:
    """Anti-centroid Visionary Creativity Adviser compatible with `san.advisers.Adviser`.

    Two ways to use it:
      1. **Direct directional query (`ask_where_to_go`)**: given a prior cloud `Z_prior` (or
         `PriorEffortField`) and stalled anchor `z0`, returns sparse beyond-horizon candidate
         directions (`outward_bulge`, `forbidden_hole`, `warp11`) — optionally augmented by a
         pluggable `direction_fn` from future visionary-creativity models.
      2. **Inside `SANSession` / `CompositeAdviser` (`advise`)**: inspects session context
         (`n_features`, `active_feature_indices`, `stalled`, optional `prior_cloud` / `forbidden_pairs`)
         and emits strictly `validate_advice_safety`-compliant `Advice` proposing under-explored
         orthogonal / disjoint Warp-11 feature pairs and beyond-horizon exploration strategies.
    """

    def __init__(
        self,
        *,
        name: str = "visionary_adviser",
        only_on_stall: bool = True,
        n_proposals: int = 3,
        direction_fn: Optional[Callable[[np.ndarray, PriorEffortField, np.random.Generator], Optional[np.ndarray]]] = None,
        seed: int = 0,
    ) -> None:
        self.name = str(name)
        self.kind = "custom"
        self.only_on_stall = bool(only_on_stall)
        self.n_proposals = max(1, int(n_proposals))
        self.direction_fn = direction_fn
        self.seed = int(seed)
        self._call_count = 0
        self.capabilities = AdviserCapabilities(
            categories=("invent_representation", "adjust_strategy"),
            supports_ask_tell=False,
            is_asynchronous=False,
            uses_external_api=False,
        )

    def ask_where_to_go(
        self,
        z0: Any,
        field: Any,
        *,
        residual_weights: Optional[Any] = None,
        n_directions: int = 4,
        k_dims: Sequence[int] = (1, 2, 3),
        solver_horizon: float = 1.0,
        clear_factor: float = 1.25,
        r_max: float = 8.0,
        seed: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Ask visionary creativity where to move next from stalled `z0`.

        Returns a list of beyond-horizon direction packets (`warp_mode`, `active_dims`,
        `direction_std`, `radius_std`, `horizon_min`, `z_target`, `sellout_cos`).
        """
        self._call_count += 1
        rng = np.random.default_rng(self.seed + 97 * self._call_count if seed is None else int(seed))
        z0_raw = np.asarray(z0, dtype=np.float64).ravel()
        pf = field if isinstance(field, PriorEffortField) else PriorEffortField().fit(field)
        z0_std = pf.to_std(z0_raw)
        v_sell = pf.sellout_direction(z0_raw)

        custom_cue = None
        if self.direction_fn is not None:
            custom_cue = self.direction_fn(z0_raw, pf, rng)

        solver = VisionaryEscapeSolver(
            k_dims=k_dims,
            n_jumps=max(1, int(n_directions)),
            warp11_frac=0.50,
            clear_factor=clear_factor,
            r_max=r_max,
            max_escalations=0,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        rep = solver.escape(
            z0_raw,
            score_fn=lambda _z: 0.0,
            field=pf,
            directional_cue=custom_cue,
            residual_weights=residual_weights,
            solver_horizon=solver_horizon,
        )
        out: List[Dict[str, Any]] = []
        for jp in rep.jumps:
            disp = pf.to_std(jp.z_landed) - z0_std
            dn = float(np.linalg.norm(disp))
            d_unit = (disp / dn) if dn > 1e-12 else np.zeros(pf.dim_, dtype=np.float64)
            out.append(
                {
                    "warp_mode": jp.warp_mode,
                    "active_dims": list(jp.active_dims),
                    "direction_std": d_unit,
                    "radius_std": float(jp.radius_std),
                    "horizon_min": float(jp.horizon_min),
                    "z_target": jp.z_landed.copy(),
                    "sellout_cos": float(jp.sellout_cos_init),
                }
            )
        return out

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        """Declarative `san.advisers.Adviser` interface proposing road-less-travelled Warp-11
        combinations outside currently active / heavily trodden features."""
        ok, _ = budget.can_spend(calls=1)
        if not ok:
            return None
        stalled = bool(context.get("stalled", False)) or any(
            getattr(q, "kind", "") in ("stall", "escape", "stalled") for q in questions
        )
        if self.only_on_stall and not stalled:
            return None

        n_features = int(context.get("n_features", 0))
        if n_features < 2:
            return None

        self._call_count += 1
        rng = np.random.default_rng(self.seed + 131 * self._call_count)
        used_raw = context.get("active_feature_indices", context.get("active_indices", []))
        used: Set[int] = {int(i) for i in used_raw if 0 <= int(i) < n_features}
        unexplored = [i for i in range(n_features) if i not in used]
        pool = unexplored if len(unexplored) >= 2 else list(range(n_features))

        # Optionally fit PriorEffortField when `prior_cloud` is in session context, wiring
        # `direction_fn`, `outward_bulge_modes`, `forbidden_pairs_`, and `road_weights_`!
        prior_cloud = context.get("prior_cloud")
        weights = np.full(len(pool), 1.0 / float(len(pool)), dtype=np.float64)
        forbidden_pairs: List[Tuple[int, int]] = []
        directed_pairs: List[Tuple[Tuple[int, int], str, str]] = []  # ((a, b), kind, source_tag)

        def _vec_to_pair(vec: np.ndarray, *, prefer_pool: Sequence[int]) -> Optional[Tuple[int, int]]:
            arr = np.asarray(vec, dtype=np.float64).ravel()
            if len(arr) != n_features:
                return None
            abs_v = np.abs(arr)
            # Rank realizable indices by |vec|, preferring unexplored pool if it carries energy
            top_all = [int(i) for i in np.argsort(-abs_v) if float(abs_v[i]) > 1e-9]
            if len(top_all) >= 2:
                return (min(top_all[0], top_all[1]), max(top_all[0], top_all[1]))
            if len(top_all) == 1:
                a0 = top_all[0]
                partners = [p for p in prefer_pool if p != a0]
                if partners:
                    b0 = int(partners[0])
                    return (min(a0, b0), max(a0, b0))
            return None

        if prior_cloud is not None:
            try:
                pf = (
                    prior_cloud
                    if isinstance(prior_cloud, PriorEffortField)
                    else PriorEffortField().fit(
                        prior_cloud,
                        salience_weights=context.get("salience_weights"),
                        confounder_cols=context.get("confounder_cols"),
                        group_ids=context.get("group_ids"),
                    )
                )
                if pf.dim_ == n_features:
                    rw = pf.road_weights_[pool]
                    if float(np.sum(rw)) > 1e-12:
                        weights = rw / float(np.sum(rw))
                    forbidden_pairs = [(a, b) for a, b, _ in pf.forbidden_pairs_ if a in pool and b in pool]
                    z0_ctx = (
                        np.asarray(context["z0"], dtype=np.float64).ravel()
                        if context.get("z0") is not None
                        else pf.mu_.copy()
                    )
                    # 1. Pluggable custom `direction_fn` hook (now wired into `advise()` as well!)
                    if self.direction_fn is not None and len(z0_ctx) == n_features:
                        u_custom = self.direction_fn(z0_ctx, pf, rng)
                        if u_custom is not None:
                            cp = _vec_to_pair(u_custom, prefer_pool=pool)
                            if cp is not None:
                                directed_pairs.append((cp, "pair_prod", "direction_fn"))
                    # 2. Outlier-robust, multi-group-checked outward bulge modes (opposing shoulders preserved!)
                    if len(z0_ctx) == n_features:
                        bulge_modes = pf.outward_bulge_modes(
                            z0_ctx,
                            top_m=max(1, self.n_proposals),
                            residual_weights=context.get("residual_weights"),
                            group_ids=context.get("group_ids"),
                        )
                        for u_b, _st, _info in bulge_modes:
                            bp = _vec_to_pair(u_b, prefer_pool=pool)
                            if bp is not None:
                                # Pick corr_diff if opposing signs on the two axes, else pair_prod
                                bkind = "corr_diff" if (float(u_b[bp[0]] * u_b[bp[1]]) < 0.0) else "pair_prod"
                                directed_pairs.append((bp, bkind, "outward_bulge"))
            except Exception:
                pass

        actions: List[AdviceAction] = []
        proposal_sources: List[str] = []
        seen_pairs: Set[Tuple[int, int]] = set()
        kinds_cycle = ("pair_prod", "xor2", "corr_diff")

        # Prioritize direction_fn + outward_bulge cues first
        for pair, pkind, src_tag in directed_pairs:
            if len(actions) >= self.n_proposals:
                break
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                actions.append(
                    AdviceAction(
                        action_type="propose_feature",
                        params={"kind": pkind, "indices": [pair[0], pair[1]]},
                        description=f"Visionary {src_tag} proposal {pkind}({pair[0]}, {pair[1]})",
                    )
                )
                proposal_sources.append(src_tag)

        for a, b in forbidden_pairs[: max(1, self.n_proposals // 2)]:
            if len(actions) >= self.n_proposals:
                break
            pair = (min(a, b), max(a, b))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                actions.append(
                    AdviceAction(
                        action_type="propose_feature",
                        params={"kind": "pair_prod", "indices": [pair[0], pair[1]]},
                        description=f"Visionary forbidden-hole proposal pair_prod({pair[0]}, {pair[1]})",
                    )
                )
                proposal_sources.append("forbidden_hole")

        attempts = 0
        while len(actions) < self.n_proposals and attempts < 20:
            attempts += 1
            chosen = rng.choice(pool, size=2, replace=False, p=weights)
            pair = (int(min(chosen[0], chosen[1])), int(max(chosen[0], chosen[1])))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            kind = kinds_cycle[len(actions) % len(kinds_cycle)]
            actions.append(
                AdviceAction(
                    action_type="propose_feature",
                    params={"kind": kind, "indices": [pair[0], pair[1]]},
                    description=f"Visionary Warp-11 road-less-travelled proposal {kind}({pair[0]}, {pair[1]})",
                )
            )
            proposal_sources.append("warp11")

        if not actions:
            return None

        budget.record_spend(calls=1)
        adv = Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category="invent_representation",
            actions=actions,
            rationale="Beyond-horizon visionary proposals (direction_fn / outward_bulge / forbidden_hole / Warp-11).",
            confidence=0.35,
            metadata={
                "source": "san.visionary.VisionaryAdviser",
                "n_unexplored": len(unexplored),
                "proposal_sources": proposal_sources,
            },
        )
        ok_safe, _ = validate_advice_safety(adv, n_features=n_features)
        return adv if ok_safe else None


# ---------------------------------------------------------------------------
# Wrap ANY Adviser (LLM / Human / Optuna / Composite) with Light Anti-Slop Deviation
# ---------------------------------------------------------------------------
class AdviceDeviationAdviser:
    """Lightweight decorator wrapping ANY `san.advisers.Adviser` to test whether advice is slop.

    Light default (`deviation_mode="lazy_on_stall"`):
      - When the session is NOT stalled (and the last advice wasn't rejected), returns the
        wrapped adviser's exact `Advice` UNCHANGED (zero extra actions, zero extra Kraft tax!).
      - On stall/rejection — or always when `deviation_mode="audit"` — appends compact,
        `validate_advice_safety`-compliant counter-proposals tagging each action's deviation role:
          1. `perturbed` (neighboring feature kind or 1-index swap),
          2. `reverse` (polarity/operator inversion, e.g. `corr_sum` <-> `corr_diff`, `pair_prod` <-> `xor2`),
          3. `orthogonal` (1 advised index + 1 disjoint unexplored index),
          4. `out_of_advice` (Warp-11 strictly disjoint indices testing if the advice is slop).
      - Tracks rolling `slop_rate` via `record_outcome(winning_stage)`.
    """

    def __init__(
        self,
        base_adviser: Any,
        *,
        deviation_mode: str = "lazy_on_stall",
        include_perturbed: bool = True,
        include_reverse: bool = True,
        include_orthogonal: bool = True,
        include_out_of_advice: bool = True,
        seed: int = 0,
    ) -> None:
        if deviation_mode not in VALID_DEVIATION_MODES:
            raise ValueError(
                f"Unknown deviation_mode={deviation_mode!r}; expected one of {sorted(VALID_DEVIATION_MODES)}"
            )
        self.base_adviser = base_adviser
        self.deviation_mode = str(deviation_mode)
        self.include_perturbed = bool(include_perturbed)
        self.include_reverse = bool(include_reverse)
        self.include_orthogonal = bool(include_orthogonal)
        self.include_out_of_advice = bool(include_out_of_advice)
        self.seed = int(seed)
        self._call_count = 0

        self.name = f"{getattr(base_adviser, 'name', 'adviser')}+deviation"
        self.kind = getattr(base_adviser, "kind", "custom")
        self.capabilities = getattr(base_adviser, "capabilities", AdviserCapabilities())

        # Empirical per-adviser calibration / slop tracker
        self.outcome_counts_: Dict[str, int] = {
            "follow": 0,
            "perturbed": 0,
            "reverse": 0,
            "orthogonal": 0,
            "out_of_advice": 0,
            "all_null": 0,
        }
        self._last_follow_failed: bool = False

    def record_outcome(self, winning_stage: Optional[str]) -> None:
        """Record which stage won on the last round so `lazy_on_stall` adapts and `slop_rate` updates."""
        key = winning_stage if winning_stage in self.outcome_counts_ else "all_null"
        self.outcome_counts_[key] += 1
        self._last_follow_failed = key != "follow"

    @property
    def slop_rate(self) -> float:
        """Fraction of non-null rounds where `reverse`, `orthogonal`, or `out_of_advice` beat `follow`."""
        wins = sum(
            self.outcome_counts_[k] for k in ("follow", "perturbed", "reverse", "orthogonal", "out_of_advice")
        )
        if wins == 0:
            return 0.0
        slop_wins = (
            self.outcome_counts_["reverse"]
            + self.outcome_counts_["orthogonal"]
            + self.outcome_counts_["out_of_advice"]
        )
        return float(slop_wins) / float(wins)

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "deviation_mode": self.deviation_mode,
            "outcome_counts": dict(self.outcome_counts_),
            "slop_rate": round(self.slop_rate, 4),
        }

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        base_adv = self.base_adviser.advise(context, questions, budget)
        if base_adv is None or base_adv.async_pending:
            return base_adv
        if self.deviation_mode == "off":
            return base_adv

        stalled = (
            bool(context.get("stalled", False))
            or bool(context.get("last_advice_rejected", False))
            or self._last_follow_failed
        )
        if self.deviation_mode == "lazy_on_stall" and not stalled:
            # Light default: pass verbatim advice through with ZERO extra actions or Kraft tax!
            return base_adv

        n_features = context.get("n_features")
        if n_features is None or int(n_features) < 2:
            return base_adv
        d = int(n_features)

        self._call_count += 1
        rng = np.random.default_rng(self.seed + 173 * self._call_count)

        # Collect all advised feature indices across base actions
        advised_indices: Set[int] = set()
        first_feat_action: Optional[AdviceAction] = None
        for act in base_adv.actions:
            if act.action_type in ("propose_feature", "propose_eki_candidate"):
                idxs = act.params.get("indices", [])
                for i in idxs:
                    if isinstance(i, int) and 0 <= i < d:
                        advised_indices.add(i)
                if first_feat_action is None:
                    first_feat_action = act

        if first_feat_action is None:
            return base_adv

        disjoint = [i for i in range(d) if i not in advised_indices]
        extra_actions: List[AdviceAction] = []
        tags: List[str] = ["follow"] * len(base_adv.actions)

        base_kind = str(first_feat_action.params.get("kind", "pair_prod"))
        base_idxs = [int(i) for i in first_feat_action.params.get("indices", [])]

        # 1. Perturbed (advice with controlled error: neighboring operator or 1-index swap)
        if self.include_perturbed and base_idxs:
            p_kind = _FEATURE_KIND_PERTURB.get(base_kind, base_kind)
            if p_kind in VALID_FEATURE_KINDS:
                p_idxs = list(base_idxs)
                if p_kind == base_kind and disjoint:
                    p_idxs[-1] = int(rng.choice(disjoint))
                extra_actions.append(
                    AdviceAction(action_type="propose_feature", params={"kind": p_kind, "indices": p_idxs})
                )
                tags.append("perturbed")

        # 2. Reverse (polarity / operator inversion)
        if self.include_reverse and base_idxs:
            r_kind = _FEATURE_KIND_REVERSE.get(base_kind)
            if r_kind is not None and r_kind in VALID_FEATURE_KINDS:
                extra_actions.append(
                    AdviceAction(action_type="propose_feature", params={"kind": r_kind, "indices": list(base_idxs)})
                )
                tags.append("reverse")

        # 3. Orthogonal (keep 1 advised index + pair with 1 disjoint unexplored index)
        if self.include_orthogonal and base_idxs and disjoint:
            orth_partner = int(rng.choice(disjoint))
            pair = sorted((base_idxs[0], orth_partner))
            extra_actions.append(
                AdviceAction(action_type="propose_feature", params={"kind": "pair_prod", "indices": pair})
            )
            tags.append("orthogonal")

        # 4. Out-of-advice (Warp 11 strictly disjoint from everything the adviser suggested!)
        if self.include_out_of_advice and len(disjoint) >= 2:
            pick = rng.choice(disjoint, size=2, replace=False)
            pair = sorted((int(pick[0]), int(pick[1])))
            extra_actions.append(
                AdviceAction(action_type="propose_feature", params={"kind": "pair_prod", "indices": pair})
            )
            tags.append("out_of_advice")

        if not extra_actions:
            return base_adv

        merged = Advice(
            adviser_name=self.name,
            adviser_kind=base_adv.adviser_kind,
            category=base_adv.category,
            actions=list(base_adv.actions) + extra_actions,
            rationale=(
                f"{base_adv.rationale} | [deviation:{self.deviation_mode}] "
                f"added {tags[len(base_adv.actions):]}"
            ),
            confidence=base_adv.confidence,
            question_id=base_adv.question_id,
            cost_usd=base_adv.cost_usd,
            tokens_used=base_adv.tokens_used,
            wall_seconds=base_adv.wall_seconds,
            metadata={
                **dict(base_adv.metadata),
                "deviation_mode": self.deviation_mode,
                "action_deviation_tags": tags,
                "base_adviser": base_adv.adviser_name,
            },
        )
        ok_safe, _ = validate_advice_safety(merged, n_features=d)
        return merged if ok_safe else base_adv


__all__ = [
    "AdviceDeviationAdviser",
    "DeviationReport",
    "VALID_DEVIATION_MODES",
    "VisionaryAdviser",
    "run_advice_deviation_ladder",
]
