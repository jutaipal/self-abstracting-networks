"""Tier 1 Strategic Meta-Auditor (`san.hasa.router`).

Sits strictly OUTSIDE the inner ASA self-abstraction loop. Reads the live diagnostic vector
(`r_BB` nonlinear residual critic, `Overfit Detector` flags, `reasoning_helper` 2D MaturityPolicy,
and available external EKI pillars) after each outer cycle and dispatches mission-command
sub-goals to Tier 2/3 workers — never micromanaging inner feature weights.

Direct mapping to compiler-verified `ParallelEKITheory.lean` Theorems 3–10:
  - High within-pillar `r_BB` (`>= 5%`) -> dispatch `2A_symbolic_asa` (Theorem 9: masked chains).
  - Representation ceiling (`r_BB < 3.5%` + headroom) & unused EKI pillars -> dispatch
    `2B_parallel_eki_scout` (Theorems 3 & 7: orthogonal sub-min fusion & correlated contrasts).
  - Overfit / Symmetry / Calibration flag -> dispatch `2C_symmetry_loss`.
  - Stall with residual headroom -> dispatch `2D_visionary_audit`.
  - Multiple accepted orthogonal pillars not yet consolidated -> dispatch `3_consolidate`.
  - Saturated noise floor -> `stop_converged` (F42 anti-tampering).
"""
from __future__ import annotations

from typing import List

from san.advisers.reasoning_helper import assess_maturity_policy

from .types import DiagnosticState, MissionSpec, Tier1Directive

_SYMMETRY_AND_LOSS_FLAGS = frozenset({
    "antisymmetry_violation",
    "wt_self_mutation_bias",
    "positive_effect_blindness",
    "negative_effect_overoptimism",
    "variant_effect_suppression",
    "ood_uncertainty_inversion",
})


class StrategicMetaAuditor:
    """Tier 1 outer router combining `reasoning_helper` + Overfit Detector + `r_BB` triage."""

    def __init__(self, mission: MissionSpec) -> None:
        self.mission = mission

    def decide(self, state: DiagnosticState) -> Tier1Directive:
        """Select the next Tier-2/Tier-3 mission-command directive from `state`."""
        cyc = int(state.cycle_idx)
        avail = set(state.available_workers)

        maturity = assess_maturity_policy(
            stall_streak=state.stall_streak,
            val_r2=state.champion_confirm_r2 if state.champion_name is not None else 0.0,
            noise_floor_r2_ceiling=self.mission.noise_floor_r2_ceiling,
            n_active=len(state.accepted_pillar_names),
        )

        # Priority 0: F42 Anti-Tampering at the irreducible noise floor (only if already clean!)
        has_sym_flags = any(f in _SYMMETRY_AND_LOSS_FLAGS for f in state.overfit_flags)
        if maturity.phase == "saturated_noise_floor" and not has_sym_flags:
            return Tier1Directive(
                cycle_idx=cyc,
                target_worker="stop_converged",
                rationale=(
                    f"F42 anti-tampering: champion {state.champion_name!r} reached noise floor "
                    f"(confirm R^2={state.champion_confirm_r2:.4f}) with clean overfit audit."
                ),
                triggered_rules=("F42",),
                f43_wall_class="reasoning_wall_or_noise_floor",
                maturity_phase=maturity.phase,
            )

        # Priority 1: Symmetry / Calibration / Overfit remediation whenever Detector flags fire
        if has_sym_flags and ("2C_symmetry_loss" in avail) and not state.symmetry_attempted:
            fired = tuple(sorted(f for f in state.overfit_flags if f in _SYMMETRY_AND_LOSS_FLAGS))
            return Tier1Directive(
                cycle_idx=cyc,
                target_worker="2C_symmetry_loss",
                rationale=(
                    f"Overfit/Symmetry Detector flagged {list(fired)}; dispatching 2C Symmetry & Loss "
                    "Reformulator before further feature search."
                ),
                triggered_rules=("OverfitDetector", "F03", "F45"),
                f43_wall_class="structural_wall",
                maturity_phase=maturity.phase,
                metadata={"flagged": list(fired)},
            )

        # Priority 2: Bootstrap or High Within-Pillar Nonlinear Residual (r_BB >= threshold)
        # Lean Theorem 9: masked depth-2 interactions require inner sequential residual peeling (ASA)!
        if ("2A_symbolic_asa" in avail) and (
            state.asa_rounds_run == 0
            or (state.adversary_rbb_r2 >= self.mission.rbb_high_threshold and state.stall_streak == 0)
        ):
            return Tier1Directive(
                cycle_idx=cyc,
                target_worker="2A_symbolic_asa",
                rationale=(
                    f"Within-pillar critic r_BB={state.adversary_rbb_r2:.4f} >= {self.mission.rbb_high_threshold:.4f} "
                    "(or initial Crystal bootstrap): dispatch 2A Inner Symbolic ASA loop (Lean Thm 9)."
                ),
                triggered_rules=("LeanThm9_MaskedChain", "F34"),
                f43_wall_class="none",
                maturity_phase=maturity.phase,
            )

        # Priority 3: Representation Ceiling (low r_BB with remaining error) -> Parallel EKI Scout!
        # Lean Theorems 3 & 7: orthogonal multi-pillar & correlated-contrast unlocks require external EKI pillars!
        hit_repr_ceiling = (
            (state.adversary_rbb_r2 < self.mission.rbb_ceiling_threshold)
            or (state.stall_streak >= 1)
            or ("2A_symbolic_asa" not in avail)
        )
        if hit_repr_ceiling and ("2B_parallel_eki_scout" in avail) and len(state.unused_eki_pillars) > 0:
            return Tier1Directive(
                cycle_idx=cyc,
                target_worker="2B_parallel_eki_scout",
                rationale=(
                    f"Representation ceiling detected (r_BB={state.adversary_rbb_r2:.4f} < "
                    f"{self.mission.rbb_ceiling_threshold:.4f}, confirm R^2={state.champion_confirm_r2:.4f}) "
                    f"with {len(state.unused_eki_pillars)} unused external EKI pillars: dispatch 2B Parallel EKI Scout "
                    "(Lean Thms 3, 4, 6, 7)."
                ),
                triggered_rules=("F43_RepresentationCeiling", "LeanThm3_OrthogonalSubMin", "LeanThm7_Contrast"),
                f43_wall_class="structural_wall",
                maturity_phase=maturity.phase,
                metadata={"candidate_pillars": list(state.unused_eki_pillars)},
            )

        # Priority 3.5: Automatic Cross-Modal OOD Detection & Full-Model Reconciliation (`2E_cross_modal_reconcile`)
        if (
            ("2E_cross_modal_reconcile" in avail)
            and not state.cross_modal_attempted
            and (state.champion_name is not None or state.asa_rounds_run > 0 or state.cross_modal_ood_detected)
        ):
            return Tier1Directive(
                cycle_idx=cyc,
                target_worker="2E_cross_modal_reconcile",
                rationale=(
                    f"Dispatching 2E Cross-Modal Full-Model Reconciliation (champion={state.champion_name!r}, "
                    f"confirm R^2={state.champion_confirm_r2:.4f}, ood_detected={state.cross_modal_ood_detected}): "
                    "OOD audit + Kantorovich/Red-Plenty Neural Stabilizer full-model merge on stabilizing screen."
                ),
                triggered_rules=("CrossModalReconcile", "RedPlentyNeuralStabilizer", "F43_CrossModal"),
                f43_wall_class="structural_wall",
                maturity_phase=maturity.phase,
            )

        # Priority 4: Tier 3 Bidirectional Crystal <-> Fluid Consolidation once >=2 pillars accepted
        if (
            ("3_consolidate" in avail)
            and not state.consolidated
            and len(state.accepted_pillar_names) >= 2
        ):
            return Tier1Directive(
                cycle_idx=cyc,
                target_worker="3_consolidate",
                rationale=(
                    f"{len(state.accepted_pillar_names)} pillars accepted ({state.accepted_pillar_names}): "
                    "dispatch Tier 3 Bidirectional Crystal <-> Fluid Consolidator (joint convex/contrast fusion + "
                    "Crystal physical variance transfer)."
                ),
                triggered_rules=("LeanThm1_Ambiguity", "LeanThm5_NoOvershoot", "LeanThm10_HASA"),
                f43_wall_class="none",
                maturity_phase=maturity.phase,
            )

        # Priority 5: Stall with residual headroom -> 2D Visionary Escape & Red-Team Audit
        if (
            ("2D_visionary_audit" in avail)
            and not state.visionary_attempted
            and (maturity.visionary_recommended or state.stall_streak >= 1)
        ):
            return Tier1Directive(
                cycle_idx=cyc,
                target_worker="2D_visionary_audit",
                rationale=(
                    f"Stalled with residual headroom (stall_streak={state.stall_streak}, "
                    f"confirm R^2={state.champion_confirm_r2:.4f}): dispatch 2D Visionary Escape & Red-Team."
                ),
                triggered_rules=("F41", "MaturityPolicy_Visionary"),
                f43_wall_class="structural_wall",
                maturity_phase=maturity.phase,
            )

        # Default: Clean convergence stop (no unverified tampering!)
        reasons: List[str] = []
        if not state.unused_eki_pillars:
            reasons.append("all EKI pillars audited")
        if state.consolidated:
            reasons.append("Crystal <-> Fluid consolidated")
        if state.stall_streak > 0:
            reasons.append(f"stalled ({state.stall_streak} cycles)")
        return Tier1Directive(
            cycle_idx=cyc,
            target_worker="stop_converged",
            rationale="H-ASA converged cleanly: " + (", ".join(reasons) if reasons else "no further productive worker."),
            triggered_rules=("F42",),
            f43_wall_class="reasoning_wall_or_noise_floor",
            maturity_phase=maturity.phase,
        )
