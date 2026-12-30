"""External H-ASA Orchestrator & Specialist Tier-2/Tier-3 Workers (`san.hasa.orchestrator`).

Implements the complete **H-ASA (Hierarchical Adversarial Self-Abstractor)** stack with the
**Hierarchical outer layer (`H-`) strictly separated OUTSIDE the inner ASA self-abstraction loop**:

  - **Tier 0 (`Tier0Gatekeeper`):** Commander's Intent (`MissionSpec`), untouched `val_confirm`
    and locked test vaults, and immutable Kraft MDL + Overfit Detector acceptance gates.
  - **Tier 1 (`StrategicMetaAuditor`):** `reasoning_helper` + Overfit Detector + `r_BB` router.
  - **Tier 2 Workers (full tactical autonomy; zero access to `val_confirm` labels or test vaults):**
      * `SymbolicASAWorker` (`2A_symbolic_asa`): wraps an unmodified inner `SANSession` as a
        black-box sequential residual-whitening & Crystal equation engine (Lean Theorem 9).
      * `ParallelEKIScoutWorker` (`2B_parallel_eki_scout`): screens external EKI pillars in
        parallel on `val_screen`, prunes F31 echoes (Lean Theorem 4), checks exact sub-min
        orthogonality (Lean Theorem 3), and proposes both convex (Theorem 5) and joint
        contrast-ridge (Theorem 7) fusions!
      * `SymmetryReformulatorWorker` (`2C_symmetry_loss`): enforces exact fixed-backbone
        antisymmetry / zero self-bias or physical uncertainty recalibration when Detector flags fire.
      * `VisionaryRedTeamWorker` (`2D_visionary_audit`): invokes `san.visionary` stall-escape
        on the inner ASA session only when Tier 1 diagnoses stall-with-headroom.
  - **Tier 3 (`CrystalFluidConsolidator`):** Bidirectional Crystal <-> Fluid consolidation —
    pairs Fluid multi-pillar point accuracy with Crystal compact laws & physical variance sigma,
    returning every candidate to Tier 0's immutable Kraft + Overfit gates.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.session.engine import SANSession

from .experimental_direction import (
    ExperimentalDirectionHead,
    ModelDiagnosticsForExperiment,
)
from .gates import (
    Tier0Gatekeeper,
    check_parallel_eki_orthogonality,
    fit_convex_or_contrast_fusion,
)
from .router import StrategicMetaAuditor
from .types import (
    CandidateEvaluation,
    DiagnosticState,
    HASARunReport,
    MissionSpec,
    ParallelEKIOrthogonalityReport,
    PillarProposal,
    Tier1Directive,
)
from .version import HASA_VERSION


def _pred_mean(out: Any) -> np.ndarray:
    """Extract a 1D float64 mean array from either a `Prediction` object or an ndarray."""
    val = out.mean if hasattr(out, "mean") else out
    return np.asarray(val, dtype=np.float64).ravel()


def estimate_nonlinear_residual_rbb(
    X_tr: np.ndarray,
    resid_tr: np.ndarray,
    X_va: np.ndarray,
    resid_va: np.ndarray,
    *,
    max_pairs: int = 32,
) -> float:
    """Lightweight NumPy proxy for the nonlinear residual critic `r_BB` (R^2 on `val_screen`).

    Probes quadratic + top pairwise product terms on residuals fit strictly on `X_tr` and
    evaluated on `X_va` (`val_screen`), returning clamped `max(0.0, R^2_va)`. Callers may also
    pass an explicit GPU/neural critic callback to `SymbolicASAWorker`.
    """
    Xtr = np.atleast_2d(np.asarray(X_tr, dtype=np.float64))
    Xva = np.atleast_2d(np.asarray(X_va, dtype=np.float64))
    rtr = np.asarray(resid_tr, dtype=np.float64).ravel()
    rva = np.asarray(resid_va, dtype=np.float64).ravel()
    var_va = float(np.var(rva))
    if var_va <= 1e-12 or Xtr.shape[0] < 10:
        return 0.0

    d = Xtr.shape[1]
    cols_tr = [np.ones(len(rtr), dtype=np.float64)]
    cols_va = [np.ones(len(rva), dtype=np.float64)]
    # Quadratic terms
    max_d = min(d, 16)
    for i in range(max_d):
        cols_tr.append(Xtr[:, i] ** 2)
        cols_va.append(Xva[:, i] ** 2)
    # Pairwise interactions (bounded for O(1ms) speed)
    added = 0
    for i in range(max_d):
        for j in range(i + 1, max_d):
            if added >= max_pairs:
                break
            cols_tr.append(Xtr[:, i] * Xtr[:, j])
            cols_va.append(Xva[:, i] * Xva[:, j])
            added += 1
        if added >= max_pairs:
            break

    Phi_tr = np.column_stack(cols_tr)
    Phi_va = np.column_stack(cols_va)
    # Ridge fit on train residuals only
    reg = np.eye(Phi_tr.shape[1], dtype=np.float64) * 1.0
    reg[0, 0] = 0.0
    try:
        w = np.linalg.solve(Phi_tr.T @ Phi_tr + reg, Phi_tr.T @ rtr)
    except np.linalg.LinAlgError:
        return 0.0
    pred_va = Phi_va @ w
    mse_va = float(np.mean((rva - pred_va) ** 2))
    return float(max(0.0, 1.0 - mse_va / var_va))


@dataclass
class ExternalEKIPillar:
    """Registered external EKI specialist pillar (pretrained model, physics engine, or prior)."""

    name: str
    predictor_fn: Callable[[np.ndarray], np.ndarray]
    sigma_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
    n_params: int = 1
    struct_bits: float = 12.0
    # Optional static physics / memorization probe arrays on val_confirm
    pred_self_mutation: Optional[np.ndarray] = None
    pred_forward: Optional[np.ndarray] = None
    pred_reverse: Optional[np.ndarray] = None
    pred_context_shuffled: Optional[np.ndarray] = None
    provenance: Optional[Dict[str, Any]] = None


class SymbolicASAWorker:
    """Tier 2A Specialist: wraps an unmodified inner `SANSession` strictly as a black box.

    Demonstrates exact architectural separation: `SANSession` has zero knowledge of H-ASA.
    """

    role = "2A_symbolic_asa"

    def __init__(
        self,
        session: SANSession,
        *,
        rounds_per_dispatch: int = 4,
        rbb_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float]] = None,
        name: str = "Crystal_SAN_ASA",
        probe_kwargs: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.session = session
        self.rounds_per_dispatch = int(max(1, rounds_per_dispatch))
        self.rbb_fn = rbb_fn or estimate_nonlinear_residual_rbb
        self.name = name
        self.probe_kwargs = dict(probe_kwargs or {})

    def run(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
    ) -> PillarProposal:
        before_tested = int(self.session.cumulative_candidates_tested)
        self.session.run(max_rounds=self.rounds_per_dispatch)
        after_tested = int(self.session.cumulative_candidates_tested)

        pred_tr = _pred_mean(self.session.predict(X_train))
        pred_sc = _pred_mean(self.session.predict(X_screen))
        pred_cf = _pred_mean(self.session.predict(X_confirm))

        # Fit compact 2-param physical residual scale sigma strictly on (X_screen, |y_screen - pred_sc|)
        abs_err_sc = np.abs(np.asarray(y_screen, dtype=np.float64).ravel() - pred_sc)
        # Use L2 norm of standardized input row as generic physical difficulty proxy when domain-agnostic
        mag_sc = np.sqrt(np.mean(np.atleast_2d(X_screen) ** 2, axis=1))
        mag_cf = np.sqrt(np.mean(np.atleast_2d(X_confirm) ** 2, axis=1))
        A_sig = np.column_stack([np.ones(len(mag_sc)), mag_sc])
        w_sig, *_ = np.linalg.lstsq(A_sig, abs_err_sc, rcond=None)
        floor_sig = max(0.05 * float(np.std(y_screen)), 1e-4)

        def _sigma_fn(X_in: np.ndarray) -> np.ndarray:
            m = np.sqrt(np.mean(np.atleast_2d(X_in) ** 2, axis=1))
            return np.maximum(w_sig[0] + w_sig[1] * m, floor_sig)

        sig_sc = _sigma_fn(X_screen)
        sig_cf = _sigma_fn(X_confirm)

        # Measure remaining within-pillar nonlinear residual critic r_BB on train -> val_screen
        rbb = float(self.rbb_fn(X_train, y_train - pred_tr, X_screen, y_screen - pred_sc))

        # Capture frozen predictor closure (uses active features & weights snapshot!)
        snap_session = self.session
        active_specs = list(self.session.active_features)
        struct_bits = float(sum(float(f.struct_bits) for f in active_specs))

        return PillarProposal(
            name=f"{self.name}_c{cycle_idx}",
            role=self.role,
            pred_screen=pred_sc,
            pred_confirm=pred_cf,
            sigma_screen=sig_sc,
            sigma_confirm=sig_cf,
            n_params=max(1, len(active_specs) + 1),
            struct_bits=struct_bits,
            n_candidates_searched=max(1, after_tested - before_tested),
            pred_self_mutation=self.probe_kwargs.get("pred_self_mutation"),
            pred_forward=self.probe_kwargs.get("pred_forward"),
            pred_reverse=self.probe_kwargs.get("pred_reverse"),
            pred_context_shuffled=self.probe_kwargs.get("pred_context_shuffled"),
            predictor_fn=lambda X_in, s=snap_session: _pred_mean(s.predict(X_in)),
            sigma_fn=_sigma_fn,
            adversary_rbb_r2=rbb,
            provenance={
                "source": "inner_SANSession",
                "active_features": [f.feature_id for f in active_specs],
                "rounds_completed": int(self.session.round_idx),
                "rbb_r2": round(rbb, 6),
            },
        )


class ParallelEKIScoutWorker:
    """Tier 2B Specialist: Parallel EKI pillar scouting, echo pruning, & joint fusion.

    Implements `ParallelEKITheory.lean` Theorems 1–7 directly:
      1. Evaluates all registered external EKI pillars **in parallel** on `val_screen`.
      2. Prunes F31 echo-chamber duplicates (`is_f31_echo_chamber`, Theorem 4).
      3. Proposes the best standalone external EKI pillar, the exact optimal convex parallel
         fusion (Theorems 1–3 & 5, preventing common-mode overshoot), AND the joint contrast-ridge
         parallel fusion (Theorem 7, solving correlated suppressors like `p1 - p2` in 1 cycle!).
    """

    role = "2B_parallel_eki_scout"

    def __init__(
        self,
        pillars: Sequence[ExternalEKIPillar],
        *,
        echo_corr_threshold: float = 0.995,
        ridge_alpha: float = 1e-3,
    ) -> None:
        self.pillars: List[ExternalEKIPillar] = list(pillars)
        self.echo_corr_threshold = float(echo_corr_threshold)
        self.ridge_alpha = float(ridge_alpha)
        self._evaluated_names: set[str] = set()

    @property
    def unused_pillar_names(self) -> List[str]:
        return [p.name for p in self.pillars if p.name not in self._evaluated_names]

    def run(
        self,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
        anchor_proposal: Optional[PillarProposal] = None,
    ) -> Tuple[List[PillarProposal], List[ParallelEKIOrthogonalityReport]]:
        y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
        proposals: List[PillarProposal] = []
        orth_audits: List[ParallelEKIOrthogonalityReport] = []

        # Step 1: Run all unscouted external EKI pillars in parallel on (X_screen, X_confirm)
        cached: List[Tuple[ExternalEKIPillar, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []
        for pil in self.pillars:
            ps = np.asarray(pil.predictor_fn(X_screen), dtype=np.float64).ravel()
            pc = np.asarray(pil.predictor_fn(X_confirm), dtype=np.float64).ravel()
            ss = None if pil.sigma_fn is None else np.asarray(pil.sigma_fn(X_screen), dtype=np.float64).ravel()
            sc = None if pil.sigma_fn is None else np.asarray(pil.sigma_fn(X_confirm), dtype=np.float64).ravel()
            cached.append((pil, ps, pc, ss, sc))
            self._evaluated_names.add(pil.name)

        if not cached:
            return proposals, orth_audits

        # Step 2: Pairwise Lean-4 Orthogonality & F31 Echo-Chamber audit (strictly on val_screen!)
        kept: List[Tuple[ExternalEKIPillar, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []
        # Sort by val_screen MSE ascending so higher-accuracy pillar is kept if two are F31 echoes
        cached.sort(key=lambda item: float(np.mean((y_sc - item[1]) ** 2)))

        for item in cached:
            pil, ps, pc, ss, sc = item
            is_echo = False
            # Compare against anchor (current champion) and already-kept pillars
            if anchor_proposal is not None:
                rep_anc = check_parallel_eki_orthogonality(
                    y_sc,
                    anchor_proposal.pred_screen,
                    ps,
                    name_a=anchor_proposal.name,
                    name_b=pil.name,
                    echo_corr_threshold=self.echo_corr_threshold,
                )
                orth_audits.append(rep_anc)
                if rep_anc.is_f31_echo_chamber:
                    is_echo = True
            for k_pil, k_ps, *_ in kept:
                rep = check_parallel_eki_orthogonality(
                    y_sc,
                    k_ps,
                    ps,
                    name_a=k_pil.name,
                    name_b=pil.name,
                    echo_corr_threshold=self.echo_corr_threshold,
                )
                orth_audits.append(rep)
                if rep.is_f31_echo_chamber:
                    is_echo = True
            if not is_echo:
                kept.append(item)

        n_screened = max(1, len(cached))

        # Step 3a: Propose each non-echo standalone EKI pillar
        for pil, ps, pc, ss, sc in kept:
            proposals.append(
                PillarProposal(
                    name=f"EKI_{pil.name}",
                    role=self.role,
                    pred_screen=ps,
                    pred_confirm=pc,
                    sigma_screen=ss,
                    sigma_confirm=sc,
                    n_params=int(pil.n_params),
                    struct_bits=float(pil.struct_bits),
                    n_candidates_searched=n_screened,
                    pred_self_mutation=pil.pred_self_mutation,
                    pred_forward=pil.pred_forward,
                    pred_reverse=pil.pred_reverse,
                    pred_context_shuffled=pil.pred_context_shuffled,
                    predictor_fn=pil.predictor_fn,
                    sigma_fn=pil.sigma_fn,
                    adversary_rbb_r2=0.02,
                    provenance={
                        "source": "parallel_eki_pillar",
                        "pillar_name": pil.name,
                        "screen_mse": round(float(np.mean((y_sc - ps) ** 2)), 6),
                        **(pil.provenance or {}),
                    },
                )
            )

        # Step 3b: Joint Parallel EKI Convex Fusion (Lean Theorems 1–3 & 5) & Contrast-Ridge Fusion (Theorem 7)
        if len(kept) >= 2:
            ps_list = [it[1] for it in kept]
            pc_list = [it[2] for it in kept]
            fns = [it[0].predictor_fn for it in kept]
            sig_fns = [it[0].sigma_fn for it in kept]
            names = [it[0].name for it in kept]
            tot_params = sum(int(it[0].n_params) for it in kept)
            tot_bits = float(sum(float(it[0].struct_bits) for it in kept)) + 4.0 * len(kept)

            # Convex simplex fusion (guaranteed zero common-mode overshoot, Lean Thm 5)
            conv_sc, conv_cf, w_conv, _ = fit_convex_or_contrast_fusion(
                y_sc, ps_list, pc_list, mode="convex"
            )
            # Calibrated ensemble spread sigma (cross-pillar disagreement + optional pillar sigma)
            spread_sc = np.std(np.column_stack(ps_list), axis=1) + 1e-4
            spread_cf = np.std(np.column_stack(pc_list), axis=1) + 1e-4
            scale_sp = float(np.mean(np.abs(y_sc - conv_sc)) / max(float(np.mean(spread_sc)), 1e-6))

            def _make_linear_fn(w_vec: np.ndarray, b0: float, fn_list: List[Callable[[np.ndarray], np.ndarray]]) -> Callable[[np.ndarray], np.ndarray]:
                def _fn(X_in: np.ndarray) -> np.ndarray:
                    P = np.column_stack([np.asarray(f(X_in), dtype=np.float64).ravel() for f in fn_list])
                    return b0 + P @ w_vec
                return _fn

            def _make_spread_sigma(scale_val: float, fn_list: List[Callable[[np.ndarray], np.ndarray]]) -> Callable[[np.ndarray], np.ndarray]:
                def _sfn(X_in: np.ndarray) -> np.ndarray:
                    P = np.column_stack([np.asarray(f(X_in), dtype=np.float64).ravel() for f in fn_list])
                    return np.maximum(scale_val * (np.std(P, axis=1) + 1e-4), 1e-4)
                return _sfn

            proposals.append(
                PillarProposal(
                    name=f"ParallelEKI_Convex_c{cycle_idx}",
                    role=self.role,
                    pred_screen=conv_sc,
                    pred_confirm=conv_cf,
                    sigma_screen=scale_sp * spread_sc,
                    sigma_confirm=scale_sp * spread_cf,
                    n_params=tot_params + len(kept),
                    struct_bits=tot_bits,
                    n_candidates_searched=n_screened + 2,
                    predictor_fn=_make_linear_fn(w_conv, 0.0, fns),
                    sigma_fn=_make_spread_sigma(scale_sp, fns),
                    adversary_rbb_r2=0.015,
                    provenance={
                        "source": "parallel_eki_convex_fusion",
                        "pillars": names,
                        "weights": [round(float(x), 4) for x in w_conv],
                        "lean_theorems": ["Thm1_Ambiguity", "Thm3_OrthogonalSubMin", "Thm5_NoOvershoot"],
                    },
                )
            )

            # Contrast-Ridge fusion (solves correlated contrast / suppressor pairs p1 - p2, Lean Thm 7!)
            cr_sc, cr_cf, w_cr, b_cr = fit_convex_or_contrast_fusion(
                y_sc, ps_list, pc_list, mode="contrast_ridge", ridge_alpha=self.ridge_alpha
            )
            scale_cr = float(np.mean(np.abs(y_sc - cr_sc)) / max(float(np.mean(spread_sc)), 1e-6))
            proposals.append(
                PillarProposal(
                    name=f"ParallelEKI_ContrastRidge_c{cycle_idx}",
                    role=self.role,
                    pred_screen=cr_sc,
                    pred_confirm=cr_cf,
                    sigma_screen=scale_cr * spread_sc,
                    sigma_confirm=scale_cr * spread_cf,
                    n_params=tot_params + len(kept) + 1,
                    struct_bits=tot_bits + 2.0,
                    n_candidates_searched=n_screened + 2,
                    predictor_fn=_make_linear_fn(w_cr, b_cr, fns),
                    sigma_fn=_make_spread_sigma(scale_cr, fns),
                    adversary_rbb_r2=0.01,
                    provenance={
                        "source": "parallel_eki_contrast_ridge",
                        "pillars": names,
                        "weights": [round(float(x), 4) for x in w_cr],
                        "intercept": round(float(b_cr), 6),
                        "lean_theorems": ["Thm7_CorrelatedContrast"],
                    },
                )
            )

        return proposals, orth_audits


class SymmetryReformulatorWorker:
    """Tier 2C Specialist: enforces exact physical symmetries (antisymmetry, zero self-bias, variance recalibration)."""

    role = "2C_symmetry_loss"

    def __init__(
        self,
        reformulator_fn: Callable[[PillarProposal, List[str], np.ndarray, np.ndarray, np.ndarray], PillarProposal],
    ) -> None:
        self.reformulator_fn = reformulator_fn

    def run(
        self,
        champion: PillarProposal,
        flags: List[str],
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
    ) -> PillarProposal:
        return self.reformulator_fn(champion, list(flags), X_screen, y_screen, X_confirm)


class VisionaryRedTeamWorker:
    """Tier 2D Specialist: stall-triggered `san.visionary` escape on inner ASA."""

    role = "2D_visionary_audit"

    def __init__(
        self,
        asa_worker: SymbolicASAWorker,
        *,
        rounds_per_dispatch: int = 3,
    ) -> None:
        self.asa_worker = asa_worker
        self.rounds_per_dispatch = int(max(1, rounds_per_dispatch))

    def run(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
    ) -> PillarProposal:
        # Temporarily widen search order / warp cleanly via public SANSession API (no internal hacks!)
        sess = self.asa_worker.session
        sess.update_strategy(
            interaction_order=min(3, max(2, int(sess.strategy.get("interaction_order", 2)) + 1)),
            warp=max(2, int(sess.strategy.get("warp", 0)) + 2),
        )
        prop = self.asa_worker.run(X_train, y_train, X_screen, y_screen, X_confirm, cycle_idx=cycle_idx)
        prop.name = f"VisionaryEscape_c{cycle_idx}"
        prop.role = self.role
        prop.provenance["source"] = "2D_visionary_escape"
        return prop


class CrystalFluidConsolidator:
    """Tier 3 Specialist: Bidirectional Crystal <-> Fluid consolidation.

    Fuses the best accepted Crystal (compact symbolic ASA + physical variance sigma) with the
    best accepted Fluid (multi-pillar Parallel EKI) on `val_screen`, checks Lean Theorem 3
    orthogonality & Theorem 4 F31 echo pruning, and submits the consolidated candidate back to
    Tier 0's immutable `val_confirm` gate!
    """

    role = "3_consolidate"

    def consolidate(
        self,
        crystal: PillarProposal,
        fluid: PillarProposal,
        y_screen: np.ndarray,
        *,
        cycle_idx: int,
        echo_corr_threshold: float = 0.995,
    ) -> Tuple[List[PillarProposal], ParallelEKIOrthogonalityReport]:
        y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
        orth = check_parallel_eki_orthogonality(
            y_sc,
            fluid.pred_screen,
            crystal.pred_screen,
            name_a=fluid.name,
            name_b=crystal.name,
            echo_corr_threshold=echo_corr_threshold,
        )
        if orth.is_f31_echo_chamber:
            return [], orth

        # Transfer Crystal physical uncertainty sigma when Fluid lacks one (or blend variances)
        if fluid.sigma_confirm is not None and crystal.sigma_confirm is not None:
            sig_sc = np.sqrt(0.5 * (fluid.sigma_screen ** 2 + crystal.sigma_screen ** 2))
            sig_cf = np.sqrt(0.5 * (fluid.sigma_confirm ** 2 + crystal.sigma_confirm ** 2))
            sig_fn = (
                (lambda X_in, sf=fluid.sigma_fn, sc=crystal.sigma_fn: np.sqrt(0.5 * (sf(X_in) ** 2 + sc(X_in) ** 2)))
                if (fluid.sigma_fn is not None and crystal.sigma_fn is not None)
                else (crystal.sigma_fn or fluid.sigma_fn)
            )
        else:
            sig_sc = crystal.sigma_screen if crystal.sigma_screen is not None else fluid.sigma_screen
            sig_cf = crystal.sigma_confirm if crystal.sigma_confirm is not None else fluid.sigma_confirm
            sig_fn = crystal.sigma_fn if crystal.sigma_fn is not None else fluid.sigma_fn

        proposals: List[PillarProposal] = []
        for mode, suffix, extra_bits in (("convex", "Convex", 4.0), ("contrast_ridge", "JointRidge", 6.0)):
            f_sc, f_cf, w_fc, b0 = fit_convex_or_contrast_fusion(
                y_sc,
                [fluid.pred_screen, crystal.pred_screen],
                [fluid.pred_confirm, crystal.pred_confirm],
                mode=mode,
            )
            pred_fn = None
            if fluid.predictor_fn is not None and crystal.predictor_fn is not None:
                wf, wc, b_val = float(w_fc[0]), float(w_fc[1]), float(b0)
                pred_fn = lambda X_in, ff=fluid.predictor_fn, cf=crystal.predictor_fn, a=wf, b=wc, c=b_val: (
                    c
                    + a * np.asarray(ff(X_in), dtype=np.float64).ravel()
                    + b * np.asarray(cf(X_in), dtype=np.float64).ravel()
                )
            proposals.append(
                PillarProposal(
                    name=f"HASA_CrystalFluid_{suffix}_c{cycle_idx}",
                    role=self.role,
                    pred_screen=f_sc,
                    pred_confirm=f_cf,
                    sigma_screen=sig_sc,
                    sigma_confirm=sig_cf,
                    n_params=int(fluid.n_params + crystal.n_params + (2 if mode == "contrast_ridge" else 1)),
                    struct_bits=float(max(fluid.struct_bits, crystal.struct_bits) + extra_bits),
                    n_candidates_searched=2,
                    predictor_fn=pred_fn,
                    sigma_fn=sig_fn,
                    adversary_rbb_r2=min(
                        fluid.adversary_rbb_r2 if fluid.adversary_rbb_r2 is not None else 0.02,
                        crystal.adversary_rbb_r2 if crystal.adversary_rbb_r2 is not None else 0.02,
                    ),
                    provenance={
                        "source": f"tier3_crystal_fluid_{mode}",
                        "fluid_pillar": fluid.name,
                        "crystal_pillar": crystal.name,
                        "weights_fluid_crystal": [round(float(w_fc[0]), 4), round(float(w_fc[1]), 4)],
                        "intercept": round(float(b0), 6),
                        "orthogonality": orth.to_dict(),
                    },
                )
            )
        return proposals, orth


class HASAOrchestrator:
    """External H-ASA Orchestrator: Hierarchical outer loop strictly OUTSIDE inner ASA.

    Coordinates Tier 0 (`Tier0Gatekeeper`), Tier 1 (`StrategicMetaAuditor`), pluggable Tier 2
    specialists (`2A_symbolic_asa`, `2B_parallel_eki_scout`, `2C_symmetry_loss`,
    `2D_visionary_audit`), and Tier 3 (`CrystalFluidConsolidator`).
    """

    def __init__(
        self,
        mission: MissionSpec,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        y_confirm: np.ndarray,
        groups_confirm: Optional[np.ndarray] = None,
        familiarity_mask_confirm: Optional[np.ndarray] = None,
        asa_worker: Optional[SymbolicASAWorker] = None,
        parallel_eki_worker: Optional[ParallelEKIScoutWorker] = None,
        symmetry_worker: Optional[SymmetryReformulatorWorker] = None,
        visionary_worker: Optional[VisionaryRedTeamWorker] = None,
        consolidator: Optional[CrystalFluidConsolidator] = None,
        future_direction_head: Optional[ExperimentalDirectionHead] = None,
        future_budget_usd: Optional[float] = None,
        future_extra_diagnostics: Optional[Dict[str, float]] = None,
    ) -> None:
        self.mission = mission
        self.X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        self.y_train = np.asarray(y_train, dtype=np.float64).ravel()
        self.X_screen = np.atleast_2d(np.asarray(X_screen, dtype=np.float64))
        self.y_screen = np.asarray(y_screen, dtype=np.float64).ravel()
        self.X_confirm = np.atleast_2d(np.asarray(X_confirm, dtype=np.float64))
        self.y_confirm = np.asarray(y_confirm, dtype=np.float64).ravel()

        self.gatekeeper = Tier0Gatekeeper(
            mission,
            self.y_confirm,
            groups_confirm=groups_confirm,
            familiarity_mask_confirm=familiarity_mask_confirm,
            y_screen=self.y_screen,
        )
        self.auditor = StrategicMetaAuditor(mission)

        self.asa_worker = asa_worker
        self.parallel_eki_worker = parallel_eki_worker
        self.symmetry_worker = symmetry_worker
        self.visionary_worker = visionary_worker
        self.consolidator = consolidator or CrystalFluidConsolidator()
        self.future_direction_head = future_direction_head
        self.future_budget_usd = future_budget_usd
        self.future_extra_diagnostics = dict(future_extra_diagnostics or {})

        self._best_crystal: Optional[PillarProposal] = None
        self._best_fluid: Optional[PillarProposal] = None
        self._accepted_pillars: Dict[str, PillarProposal] = {}
        self._orth_audits: List[ParallelEKIOrthogonalityReport] = []
        self._directives: List[Tier1Directive] = []

    def _available_worker_ids(self) -> List[str]:
        out: List[str] = []
        if self.asa_worker is not None:
            out.append("2A_symbolic_asa")
        if self.parallel_eki_worker is not None:
            out.append("2B_parallel_eki_scout")
        if self.symmetry_worker is not None:
            out.append("2C_symmetry_loss")
        if self.visionary_worker is not None:
            out.append("2D_visionary_audit")
        if self.consolidator is not None:
            out.append("3_consolidate")
        return out

    def run(self, *, max_cycles: Optional[int] = None) -> HASARunReport:
        """Execute the external H-ASA outer mission loop until convergence or budget cap."""
        t0 = time.perf_counter()
        cap_cycles = int(self.mission.max_cycles if max_cycles is None else max_cycles)
        stall_streak = 0
        latest_rbb = 1.0
        latest_overfit_verdict = "clean"
        latest_overfit_flags: List[str] = []
        asa_runs = 0
        eki_runs = 0
        consolidated = False
        symmetry_attempted = False
        visionary_attempted = False
        stop_reason = "max_cycles_reached"

        for cyc in range(1, cap_cycles + 1):
            if (time.perf_counter() - t0) >= float(self.mission.max_wall_seconds):
                stop_reason = "wall_budget_exhausted"
                break

            champ_ev = self.gatekeeper.champion_eval
            state = DiagnosticState(
                cycle_idx=cyc,
                champion_name=None if champ_ev is None else champ_ev.proposal_name,
                champion_role=None if champ_ev is None else champ_ev.role,
                champion_confirm_mae=float("inf") if champ_ev is None else champ_ev.confirm_mae,
                champion_confirm_r2=0.0 if champ_ev is None else champ_ev.confirm_r2,
                champion_cat_resistance=0.0 if champ_ev is None else champ_ev.confirm_cat_resistance,
                adversary_rbb_r2=float(latest_rbb),
                stall_streak=stall_streak,
                overfit_verdict=latest_overfit_verdict,
                overfit_flags=list(latest_overfit_flags),
                available_workers=self._available_worker_ids(),
                unused_eki_pillars=[] if self.parallel_eki_worker is None else self.parallel_eki_worker.unused_pillar_names,
                accepted_pillar_names=list(self._accepted_pillars.keys()),
                consolidated=consolidated,
                symmetry_attempted=symmetry_attempted,
                visionary_attempted=visionary_attempted,
                asa_rounds_run=asa_runs,
                parallel_eki_runs=eki_runs,
            )

            directive = self.auditor.decide(state)
            self._directives.append(directive)

            if directive.target_worker == "stop_converged":
                stop_reason = directive.rationale
                break

            proposals_this_cycle: List[PillarProposal] = []

            if directive.target_worker == "2A_symbolic_asa" and self.asa_worker is not None:
                asa_runs += 1
                prop = self.asa_worker.run(
                    self.X_train, self.y_train, self.X_screen, self.y_screen, self.X_confirm, cycle_idx=cyc
                )
                if prop.adversary_rbb_r2 is not None:
                    latest_rbb = float(prop.adversary_rbb_r2)
                proposals_this_cycle.append(prop)

            elif directive.target_worker == "2B_parallel_eki_scout" and self.parallel_eki_worker is not None:
                eki_runs += 1
                props, orths = self.parallel_eki_worker.run(
                    self.X_screen,
                    self.y_screen,
                    self.X_confirm,
                    cycle_idx=cyc,
                    anchor_proposal=self.gatekeeper.champion_proposal,
                )
                self._orth_audits.extend(orths)
                proposals_this_cycle.extend(props)

            elif directive.target_worker == "2C_symmetry_loss" and self.symmetry_worker is not None:
                symmetry_attempted = True
                base_prop = self.gatekeeper.champion_proposal or (
                    self._best_crystal or self._best_fluid
                )
                if base_prop is not None:
                    prop = self.symmetry_worker.run(
                        base_prop, latest_overfit_flags, self.X_screen, self.y_screen, self.X_confirm
                    )
                    proposals_this_cycle.append(prop)

            elif directive.target_worker == "2D_visionary_audit" and self.visionary_worker is not None:
                visionary_attempted = True
                prop = self.visionary_worker.run(
                    self.X_train, self.y_train, self.X_screen, self.y_screen, self.X_confirm, cycle_idx=cyc
                )
                if prop.adversary_rbb_r2 is not None:
                    latest_rbb = float(prop.adversary_rbb_r2)
                proposals_this_cycle.append(prop)

            elif directive.target_worker == "3_consolidate":
                consolidated = True
                if self._best_crystal is not None and self._best_fluid is not None:
                    c_props, orth = self.consolidator.consolidate(
                        self._best_crystal,
                        self._best_fluid,
                        self.y_screen,
                        cycle_idx=cyc,
                        echo_corr_threshold=self.mission.echo_corr_threshold,
                    )
                    self._orth_audits.append(orth)
                    proposals_this_cycle.extend(c_props)

            # Screen-rank multiple proposals inside a cycle so best screen candidate is gated first
            if len(proposals_this_cycle) > 1:
                proposals_this_cycle.sort(
                    key=lambda p: float(np.mean((self.y_screen - np.asarray(p.pred_screen).ravel()) ** 2))
                )

            accepted_any = False
            for prop in proposals_this_cycle:
                ev = self.gatekeeper.evaluate_and_gate(prop, cycle_idx=cyc)
                latest_overfit_verdict = ev.overfit_verdict
                latest_overfit_flags = list(ev.overfit_flags)
                if ev.accepted:
                    accepted_any = True
                    self._accepted_pillars[prop.name] = prop
                    if prop.role in ("2A_symbolic_asa", "2D_visionary_audit"):
                        self._best_crystal = prop
                    elif prop.role == "2B_parallel_eki_scout":
                        self._best_fluid = prop
                    elif prop.role == "2C_symmetry_loss":
                        if self._best_crystal is not None and self._best_fluid is None:
                            self._best_crystal = prop
                        else:
                            self._best_fluid = prop
                else:
                    # Track Crystal even if blocked only by symmetry so 2C can reformulate it!
                    if prop.role == "2A_symbolic_asa" and self._best_crystal is None:
                        self._best_crystal = prop

            if accepted_any:
                stall_streak = 0
                if self.gatekeeper.champion_eval is not None:
                    latest_overfit_verdict = self.gatekeeper.champion_eval.overfit_verdict
                    latest_overfit_flags = list(self.gatekeeper.champion_eval.overfit_flags)
            else:
                stall_streak += 1

            # Optional Active Doubt / Leave-One-Out EKI eviction against prior-independent shadow
            if self.mission.enable_active_doubt:
                evict_ev = self.gatekeeper.run_active_doubt_eviction(cycle_idx=cyc)
                if evict_ev is not None and self.gatekeeper.champion_eval is not None:
                    latest_overfit_verdict = self.gatekeeper.champion_eval.overfit_verdict
                    latest_overfit_flags = list(self.gatekeeper.champion_eval.overfit_flags)

        champ_ev = self.gatekeeper.champion_eval
        future_dir_payload: Optional[Dict[str, Any]] = None
        if self.future_direction_head is not None:
            epist = 1.0 if champ_ev is None else float(np.clip(1.0 - champ_ev.confirm_r2, 0.0, 1.0))
            cat_rate = 0.0 if champ_ev is None else float(np.clip(1.0 - champ_ev.confirm_cat_resistance, 0.0, 1.0))
            extras = self.future_extra_diagnostics
            diag_exp = ModelDiagnosticsForExperiment(
                unexplained_epistemic_var=epist,
                adversary_rbb_r2=float(max(0.0, latest_rbb)),
                catastrophic_error_rate=cat_rate,
                buried_core_cat_rate=float(extras.get("buried_core_cat_rate", 0.0)),
                antisymmetry_violation=float(extras.get("antisymmetry_violation", 0.0)),
                positive_effect_blindness=float(extras.get("positive_effect_blindness", 0.0)),
                scaffold_familiarity_gap=float(extras.get("scaffold_familiarity_gap", 0.0)),
                cross_assay_gap=float(extras.get("cross_assay_gap", 0.0)),
                missing_3d_structure_frac=float(extras.get("missing_3d_structure_frac", 0.0)),
                aleatoric_noise_floor_hit=bool(extras.get("aleatoric_noise_floor_hit", False)),
                overfit_flags=tuple(latest_overfit_flags),
            )
            ranked_sources = self.future_direction_head.rank_data_types(diag_exp)
            plan_uncon = self.future_direction_head.plan_unconstrained(diag_exp)
            future_dir_payload = {
                "diagnostics_signals": diag_exp.signal_vector(),
                "ranked_data_types": [r.to_dict() for r in ranked_sources],
                "unconstrained_plan": plan_uncon.to_dict(),
                "budgeted_plan": (
                    None
                    if self.future_budget_usd is None
                    else self.future_direction_head.plan_with_budget(diag_exp, float(self.future_budget_usd)).to_dict()
                ),
            }

        return HASARunReport(
            mission=self.mission,
            champion_name=None if champ_ev is None else champ_ev.proposal_name,
            champion_role=None if champ_ev is None else champ_ev.role,
            champion_eval=champ_ev,
            cycles_completed=len(self._directives),
            wall_seconds=time.perf_counter() - t0,
            cumulative_candidates_tested=int(self.gatekeeper.cumulative_candidates_tested),
            directives=list(self._directives),
            evaluations=list(self.gatekeeper.history),
            orthogonality_audits=list(self._orth_audits),
            crystal_name=None if self._best_crystal is None else self._best_crystal.name,
            fluid_name=None if self._best_fluid is None else self._best_fluid.name,
            stop_reason=stop_reason,
            hasa_version=HASA_VERSION,
            future_directions=future_dir_payload,
            prior_independent_shadow_name=(
                None
                if self.gatekeeper.prior_independent_shadow_proposal is None
                else self.gatekeeper.prior_independent_shadow_proposal.name
            ),
            active_doubt_events=list(self.gatekeeper.active_doubt_events),
        )

    def evaluate_locked_vault(
        self,
        vault_name: str,
        X_test: np.ndarray,
        y_test: np.ndarray,
        *,
        groups_test: Optional[np.ndarray] = None,
        familiarity_mask_test: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Delegate read-only untouched test evaluation to Tier 0 Gatekeeper."""
        return self.gatekeeper.evaluate_locked_vault(
            vault_name,
            X_test,
            y_test,
            groups_test=groups_test,
            familiarity_mask_test=familiarity_mask_test,
        )
