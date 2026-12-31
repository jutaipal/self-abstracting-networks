"""Recursive H-ASA Specialists & Reversible Pareto Parent Consolidator (`san.hasa.specialists`).

Implements the middle levels of recursive Adversarial Self-Abstraction (strictly OUTSIDE
the inner ASA loop):
  1. `MatchedDecoyRepresentationSpecialist`: screens external sources against matched permuted
     decoys (resolving Lean `HASADirectingTheory` Theorems 5–6: hidden-sign `Z` vs. pure noise)
     and fits joint convex / contrast-ridge representations (Lean `ParallelEKITheory` Thms 3–7).
  2. `FormulationSpecialist`: challenges the assumed law — tests & repairs physical invariants
     (exact antisymmetry, zero WT self-bias), monotone response-link / dynamic-range distortion,
     and group-level measurement/assay offsets.
  3. `ParetoParentConsolidator`: tests joint gains, runs **leave-one-out ablation** to prune
     deadweight contributions (Lean `HASADirectingTheory` Thm 8), and retains distinct Pareto
     options for accuracy, interpretability, and catastrophic-error resistance (Thm 7) with full
     backtrack provenance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .gates import (
    Tier0Gatekeeper,
    check_parallel_eki_orthogonality,
    fit_convex_or_contrast_fusion,
)
from .orchestrator import ExternalEKIPillar
from .types import CandidateEvaluation, ParallelEKIOrthogonalityReport, PillarProposal


@dataclass
class DecoyProbeResult:
    """Result of comparing one external source against matched permuted decoys on `val_screen`."""

    source_name: str
    raw_r2_on_residual: float
    decoy_mean_r2: float
    decoy_max_r2: float
    decoy_gap: float                           # raw_r2 - decoy_max_r2 (strictly > 0 iff beats all decoys)
    z_score_vs_decoy: float
    passed_decoy: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_name": self.source_name,
            "raw_r2_on_residual": round(float(self.raw_r2_on_residual), 6),
            "decoy_mean_r2": round(float(self.decoy_mean_r2), 6),
            "decoy_max_r2": round(float(self.decoy_max_r2), 6),
            "decoy_gap": round(float(self.decoy_gap), 6),
            "z_score_vs_decoy": round(float(self.z_score_vs_decoy), 4),
            "passed_decoy": bool(self.passed_decoy),
        }


@dataclass
class SpecialistFeedback:
    """Structured upward report returned by any H-ASA specialist to its parent."""

    specialist_name: str
    action_type: str
    action_cost: float
    proposals: List[PillarProposal] = field(default_factory=list)
    probe_results: List[DecoyProbeResult] = field(default_factory=list)
    counterexample_summary: str = ""
    needs_escalation: bool = False
    escalation_request: str = ""               # e.g. "need_new_representation" | "need_formulation_check" | "irreducible_noise"
    delegated_subquestion: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParetoPortfolio:
    """Distinct frozen options retained by Parent Consolidation (Lean `HASADirectingTheory` Thm 7)."""

    best_accuracy: Optional[Tuple[PillarProposal, CandidateEvaluation]] = None
    best_interpretable: Optional[Tuple[PillarProposal, CandidateEvaluation]] = None
    best_catastrophic_resistance: Optional[Tuple[PillarProposal, CandidateEvaluation]] = None
    pruned_by_loo: List[str] = field(default_factory=list)
    all_frontier_names: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        def _pack(item: Optional[Tuple[PillarProposal, CandidateEvaluation]]) -> Optional[Dict[str, Any]]:
            if item is None:
                return None
            p, ev = item
            return {
                "name": p.name,
                "role": p.role,
                "n_params": int(p.n_params),
                "struct_bits": round(float(p.struct_bits), 3),
                "confirm_mae": round(float(ev.confirm_mae), 6),
                "confirm_r2": round(float(ev.confirm_r2), 6),
                "confirm_cat_resistance": round(float(ev.confirm_cat_resistance), 6),
            }

        return {
            "best_accuracy": _pack(self.best_accuracy),
            "best_interpretable": _pack(self.best_interpretable),
            "best_catastrophic_resistance": _pack(self.best_catastrophic_resistance),
            "pruned_by_loo": list(self.pruned_by_loo),
            "all_frontier_names": list(self.all_frontier_names),
        }


def _corr_sq(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    da = float(np.dot(a0, a0))
    db = float(np.dot(b0, b0))
    if da <= 1e-12 or db <= 1e-12:
        return 0.0
    c = float(np.dot(a0, b0))
    return float((c * c) / (da * db))


class MatchedDecoyRepresentationSpecialist:
    """Representation specialist that compares every candidate external source against matched decoys.

    Solves the hidden-sign `Z` vs. pure-noise impossibility (Lean `HASADirectingTheory` Thms 5–6):
      - `probe_catalogue(...)`: low-cost matched-decoy screen strictly on `val_screen`.
      - `build_representation(...)`: fits decoy-passing sources via convex & contrast-ridge fusion
        (also checking pairwise contrasts `s_i - s_j` for suppressor pairs!) and prunes F31 echoes.
    """

    def __init__(
        self,
        catalogue: Sequence[ExternalEKIPillar],
        *,
        n_decoys: int = 12,
        decoy_z_threshold: float = 2.5,
        decoy_gap_floor: float = 0.015,
        echo_corr_threshold: float = 0.995,
        probe_cost: float = 0.20,
        fit_cost: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.catalogue: List[ExternalEKIPillar] = list(catalogue)
        self.n_decoys = max(4, int(n_decoys))
        self.decoy_z_threshold = float(decoy_z_threshold)
        self.decoy_gap_floor = float(decoy_gap_floor)
        self.echo_corr_threshold = float(echo_corr_threshold)
        self.probe_cost = float(probe_cost)
        self.fit_cost = float(fit_cost)
        self.seed = int(seed)
        self._last_probe: List[DecoyProbeResult] = []
        self._cached_screen: Dict[str, np.ndarray] = {}
        self._cached_confirm: Dict[str, np.ndarray] = {}

    def probe_catalogue(
        self,
        X_screen: np.ndarray,
        residual_screen: np.ndarray,
        *,
        cycle_idx: int = 1,
        groups_screen: Optional[np.ndarray] = None,
        robust_rank: bool = False,
    ) -> SpecialistFeedback:
        """Cheaply probe all external sources against matched permuted decoys on `val_screen`.

        When `groups_screen` is provided, permutations are strictly within-group (fixing
        cluster-exchangeability inflation). Set `robust_rank=True` on heavy-tail outlier domains
        to score winsorized ranks instead of raw Pearson r^2.
        """
        r = np.asarray(residual_screen, dtype=np.float64).ravel()
        rng = np.random.default_rng(self.seed + 97 * int(cycle_idx))
        results: List[DecoyProbeResult] = []

        # Precompute within-group index blocks when groups_screen is supplied
        group_blocks: Optional[List[np.ndarray]] = None
        if groups_screen is not None:
            g_arr = np.asarray(groups_screen).ravel()
            if len(g_arr) == len(r):
                blocks = [np.where(g_arr == g)[0] for g in np.unique(g_arr)]
                if any(len(b) >= 2 for b in blocks):
                    group_blocks = blocks

        def _permute_vec(vec: np.ndarray) -> np.ndarray:
            if group_blocks is None:
                return vec[rng.permutation(len(vec))]
            out = vec.copy()
            for blk in group_blocks:
                if len(blk) >= 2:
                    out[blk] = vec[blk[rng.permutation(len(blk))]]
            return out

        def _score_pair(a: np.ndarray, b: np.ndarray) -> float:
            if not robust_rank:
                return _corr_sq(a, b)
            # Winsorize at [q01, q99] then rank-transform (immune to 1% heavy-tail spikes)
            a_c = np.clip(a, float(np.quantile(a, 0.01)), float(np.quantile(a, 0.99)))
            b_c = np.clip(b, float(np.quantile(b, 0.01)), float(np.quantile(b, 0.99)))
            ra = np.empty_like(a_c, dtype=np.float64)
            rb = np.empty_like(b_c, dtype=np.float64)
            ra[np.argsort(a_c)] = np.arange(len(a_c), dtype=np.float64)
            rb[np.argsort(b_c)] = np.arange(len(b_c), dtype=np.float64)
            return _corr_sq(ra, rb)

        # Also screen pairwise differences (suppressors!) only via linear projections of sources
        src_vecs: List[Tuple[str, np.ndarray]] = []
        for pil in self.catalogue:
            if pil.name not in self._cached_screen:
                self._cached_screen[pil.name] = np.asarray(pil.predictor_fn(X_screen), dtype=np.float64).ravel()
            s = self._cached_screen[pil.name]
            src_vecs.append((pil.name, s))

            raw_r2 = _score_pair(r, s)
            decoy_r2s = np.empty(self.n_decoys, dtype=np.float64)
            for k in range(self.n_decoys):
                s_perm = _permute_vec(s)
                decoy_r2s[k] = _score_pair(r, s_perm)
            d_mean = float(np.mean(decoy_r2s))
            d_std = float(np.std(decoy_r2s)) + 1e-6
            d_max = float(np.max(decoy_r2s))
            gap = float(raw_r2 - d_max)
            z = float((raw_r2 - d_mean) / d_std)
            passed = bool((gap >= self.decoy_gap_floor) and (z >= self.decoy_z_threshold))
            results.append(
                DecoyProbeResult(
                    source_name=pil.name,
                    raw_r2_on_residual=raw_r2,
                    decoy_mean_r2=d_mean,
                    decoy_max_r2=d_max,
                    decoy_gap=gap,
                    z_score_vs_decoy=z,
                    passed_decoy=passed,
                )
            )

        # Pairwise suppressor probe: catch `s_i - s_j` contrasts whose marginals look weak
        if len(src_vecs) >= 2 and not any(res.passed_decoy for res in results):
            best_pair_gap = -1.0
            best_pair_names: Optional[Tuple[str, str]] = None
            max_check = min(len(src_vecs), 6)
            for i in range(max_check):
                for j in range(i + 1, max_check):
                    nm_i, si = src_vecs[i]
                    nm_j, sj = src_vecs[j]
                    si_n = (si - float(np.mean(si))) / (float(np.std(si)) + 1e-8)
                    sj_n = (sj - float(np.mean(sj))) / (float(np.std(sj)) + 1e-8)
                    diff = si_n - sj_n
                    raw_d = _score_pair(r, diff)
                    dec_d = np.array([_score_pair(r, _permute_vec(diff)) for _ in range(self.n_decoys)])
                    gap_d = float(raw_d - float(np.max(dec_d)))
                    z_d = float((raw_d - float(np.mean(dec_d))) / (float(np.std(dec_d)) + 1e-6))
                    if gap_d >= self.decoy_gap_floor and z_d >= self.decoy_z_threshold and gap_d > best_pair_gap:
                        best_pair_gap = gap_d
                        best_pair_names = (nm_i, nm_j)
            if best_pair_names is not None:
                for res in results:
                    if res.source_name in best_pair_names:
                        res.passed_decoy = True
                        res.decoy_gap = max(res.decoy_gap, best_pair_gap)
                        res.z_score_vs_decoy = max(res.z_score_vs_decoy, self.decoy_z_threshold + 1.0)

        results.sort(key=lambda x: x.decoy_gap, reverse=True)
        self._last_probe = results
        n_pass = sum(1 for x in results if x.passed_decoy)
        if n_pass == 0:
            return SpecialistFeedback(
                specialist_name="MatchedDecoyRepresentationSpecialist",
                action_type="probe_decoy",
                action_cost=self.probe_cost,
                probe_results=results,
                counterexample_summary="No external source beat its matched permuted decoy on val_screen residuals.",
                needs_escalation=True,
                escalation_request="irreducible_noise_or_missing_formulation",
                metadata={"n_passed_decoy": 0, "max_decoy_gap": results[0].decoy_gap if results else 0.0},
            )
        return SpecialistFeedback(
            specialist_name="MatchedDecoyRepresentationSpecialist",
            action_type="probe_decoy",
            action_cost=self.probe_cost,
            probe_results=results,
            counterexample_summary=f"{n_pass}/{len(results)} external sources beat matched decoys (top gap={results[0].decoy_gap:.3f}).",
            needs_escalation=False,
            metadata={"n_passed_decoy": n_pass, "max_decoy_gap": results[0].decoy_gap},
        )

    def build_representation(
        self,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
        anchor_proposal: Optional[PillarProposal] = None,
        preferred_source_names: Optional[Sequence[str]] = None,
        max_sources: int = 3,
    ) -> Tuple[SpecialistFeedback, List[ParallelEKIOrthogonalityReport]]:
        """Fit decoy-passing external source(s) into joint convex & contrast-ridge proposals."""
        y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
        orth_audits: List[ParallelEKIOrthogonalityReport] = []

        # Select candidate sources: decoy winners first (or explicit hint subset if provided)
        passing_names = {r.source_name for r in self._last_probe if r.passed_decoy}
        if preferred_source_names:
            cand_pillars = [p for p in self.catalogue if p.name in set(preferred_source_names)]
            if not cand_pillars:
                cand_pillars = [p for p in self.catalogue if (not passing_names or p.name in passing_names)]
        elif passing_names:
            rank_map = {r.source_name: i for i, r in enumerate(self._last_probe)}
            cand_pillars = sorted(
                [p for p in self.catalogue if p.name in passing_names],
                key=lambda p: rank_map.get(p.name, 999),
            )[:max_sources]
        else:
            # If called without a prior decoy probe, screen quickly on raw y_screen
            cand_pillars = list(self.catalogue)[:max_sources]

        if not cand_pillars:
            return (
                SpecialistFeedback(
                    specialist_name="MatchedDecoyRepresentationSpecialist",
                    action_type="representation",
                    action_cost=self.fit_cost,
                    counterexample_summary="No external sources selected for representation fitting.",
                    needs_escalation=True,
                    escalation_request="irreducible_noise",
                ),
                orth_audits,
            )

        # Evaluate selected sources on screen & confirm, pruning F31 echoes strictly on val_screen
        kept: List[Tuple[ExternalEKIPillar, np.ndarray, np.ndarray]] = []
        for pil in cand_pillars:
            ps = self._cached_screen.get(pil.name)
            if ps is None:
                ps = np.asarray(pil.predictor_fn(X_screen), dtype=np.float64).ravel()
                self._cached_screen[pil.name] = ps
            pc = self._cached_confirm.get(pil.name)
            if pc is None:
                pc = np.asarray(pil.predictor_fn(X_confirm), dtype=np.float64).ravel()
                self._cached_confirm[pil.name] = pc

            is_echo = False
            if anchor_proposal is not None:
                rep_anc = check_parallel_eki_orthogonality(
                    y_sc, anchor_proposal.pred_screen, ps,
                    name_a=anchor_proposal.name, name_b=pil.name,
                    echo_corr_threshold=self.echo_corr_threshold,
                )
                orth_audits.append(rep_anc)
                if rep_anc.is_f31_echo_chamber:
                    is_echo = True
            for k_pil, k_ps, _ in kept:
                rep = check_parallel_eki_orthogonality(
                    y_sc, k_ps, ps, name_a=k_pil.name, name_b=pil.name,
                    echo_corr_threshold=self.echo_corr_threshold,
                )
                orth_audits.append(rep)
                if rep.is_f31_echo_chamber:
                    is_echo = True
            if not is_echo:
                kept.append((pil, ps, pc))

        if not kept:
            return (
                SpecialistFeedback(
                    specialist_name="MatchedDecoyRepresentationSpecialist",
                    action_type="representation",
                    action_cost=self.fit_cost,
                    counterexample_summary="All candidate sources were F31 echoes of existing model.",
                    needs_escalation=True,
                    escalation_request="need_formulation_or_stop",
                ),
                orth_audits,
            )

        proposals: List[PillarProposal] = []
        n_searched = max(1, len(self.catalogue))

        # Fit affine-recalibrated standalone proposals (handles arbitrary unit scaling of external sources!)
        for pil, ps, pc in kept:
            s_sc, s_cf, w_s, b_s = fit_convex_or_contrast_fusion(
                y_sc, [ps], [pc], mode="contrast_ridge", ridge_alpha=1e-2
            )
            # Also include raw unscaled prediction if better calibrated
            raw_mse = float(np.mean((y_sc - ps) ** 2))
            aff_mse = float(np.mean((y_sc - s_sc) ** 2))
            if raw_mse <= aff_mse * 1.02:
                use_sc, use_cf = ps, pc
                use_fn = pil.predictor_fn
                bits = float(pil.struct_bits)
            else:
                use_sc, use_cf = s_sc, s_cf
                w0, b0 = float(w_s[0]), float(b_s)
                use_fn = lambda X_in, f=pil.predictor_fn, a=w0, b=b0: b + a * np.asarray(f(X_in), dtype=np.float64).ravel()
                bits = float(pil.struct_bits) + 2.0
            proposals.append(
                PillarProposal(
                    name=f"Rep_{pil.name}_c{cycle_idx}",
                    role="2B_parallel_eki_scout",
                    pred_screen=use_sc,
                    pred_confirm=use_cf,
                    n_params=int(pil.n_params) + 1,
                    struct_bits=bits,
                    n_candidates_searched=n_searched,
                    pred_self_mutation=pil.pred_self_mutation,
                    pred_forward=pil.pred_forward,
                    pred_reverse=pil.pred_reverse,
                    pred_context_shuffled=pil.pred_context_shuffled,
                    predictor_fn=use_fn,
                    sigma_fn=pil.sigma_fn,
                    adversary_rbb_r2=0.02,
                    provenance={"source": "matched_decoy_representation", "pillar": pil.name},
                )
            )

        # Joint Parallel EKI fusion (convex + contrast-ridge) when >=2 non-echo sources passed decoy!
        if len(kept) >= 2:
            ps_list = [it[1] for it in kept]
            pc_list = [it[2] for it in kept]
            fns = [it[0].predictor_fn for it in kept]
            names = [it[0].name for it in kept]
            base_bits = float(sum(float(it[0].struct_bits) for it in kept))
            # Scale ridge penalty gently with screen size so large-N multi-cluster fits don't overfit correlated tools
            eff_ridge = max(1e-2, 0.01 * float(len(y_sc)))
            for mode, tag in (("convex", "Convex"), ("contrast_ridge", "Contrast")):
                f_sc, f_cf, w_v, b0 = fit_convex_or_contrast_fusion(
                    y_sc, ps_list, pc_list, mode=mode, ridge_alpha=eff_ridge
                )

                def _mk_fn(wv: np.ndarray, b_val: float, fl: List[Callable[[np.ndarray], np.ndarray]]) -> Callable[[np.ndarray], np.ndarray]:
                    def _f(X_in: np.ndarray) -> np.ndarray:
                        P = np.column_stack([np.asarray(fn(X_in), dtype=np.float64).ravel() for fn in fl])
                        return b_val + P @ wv
                    return _f

                proposals.append(
                    PillarProposal(
                        name=f"Rep_Parallel_{tag}_c{cycle_idx}",
                        role="2B_parallel_eki_scout",
                        pred_screen=f_sc,
                        pred_confirm=f_cf,
                        n_params=sum(int(it[0].n_params) for it in kept) + len(kept) + 1,
                        struct_bits=base_bits + 4.0 * len(kept),
                        n_candidates_searched=n_searched + 2,
                        predictor_fn=_mk_fn(w_v, b0, fns),
                        adversary_rbb_r2=0.015,
                        provenance={"source": f"matched_decoy_parallel_{mode}", "pillars": names, "weights": [round(float(x), 4) for x in w_v]},
                    )
                )

        return (
            SpecialistFeedback(
                specialist_name="MatchedDecoyRepresentationSpecialist",
                action_type="representation",
                action_cost=self.fit_cost,
                proposals=proposals,
                counterexample_summary=f"Built {len(proposals)} representation proposals from {len(kept)} decoy-validated sources.",
                needs_escalation=False,
            ),
            orth_audits,
        )


class FormulationSpecialist:
    """Formulation specialist: questions the assumed law, tests invariants, target links & assay shifts.

    Repairs formulation failures strictly on `val_screen`:
      1. **Nonlinear target-link / response-slope distortion & suppression:** fits compact
         monotone polynomial/signed-power link `g(pred) = b0 + b1*p + b2*p*|p| + b3*p^3`.
      2. **Group / measurement nuisance offsets:** when `groups_screen` shows high `group_bias_rmse`,
         fits an invariant nuisance-adjusted baseline or residual recalibration.
      3. **Exact physical symmetry / antisymmetry repair:** optional domain callback for enforcing
         `f(A->A) = 0` and `f(A->B) + f(B->A) = 0`.
    """

    def __init__(
        self,
        *,
        action_cost: float = 0.85,
        symmetry_hook: Optional[Callable[[PillarProposal, np.ndarray, np.ndarray, np.ndarray], PillarProposal]] = None,
    ) -> None:
        self.action_cost = float(action_cost)
        self.symmetry_hook = symmetry_hook

    def diagnose_formulation(
        self,
        y_screen: np.ndarray,
        pred_screen: np.ndarray,
        *,
        groups_screen: Optional[np.ndarray] = None,
        wt_self_bias: float = 0.0,
        antisym_violation: float = 0.0,
    ) -> Dict[str, float]:
        """Cheap pre-action formulation diagnostics on `val_screen` (zero peeking on confirm/test)."""
        y = np.asarray(y_screen, dtype=np.float64).ravel()
        p = np.asarray(pred_screen, dtype=np.float64).ravel()
        std_y = float(np.std(y)) + 1e-8
        std_p = float(np.std(p))

        # Check nonlinear link gain: R^2 improvement from adding p*|p| and p^3 on val_screen
        resid_lin = y - p
        mse_lin = float(np.mean(resid_lin ** 2)) + 1e-12
        p_n = (p - float(np.mean(p))) / (std_p + 1e-8)
        Phi = np.column_stack([np.ones(len(p)), p_n, p_n * np.abs(p_n), p_n ** 3])
        reg = np.eye(4) * 1e-2
        reg[0, 0] = 0.0
        w = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y)
        mse_nl = float(np.mean((y - Phi @ w) ** 2))
        link_gain = float(max(0.0, (mse_lin - mse_nl) / mse_lin))

        # Check group-level nuisance bias
        grp_bias_ratio = 0.0
        if groups_screen is not None:
            g = np.asarray(list(groups_screen))
            b2 = []
            for gv in np.unique(g):
                m = g == gv
                if int(np.sum(m)) >= 5:
                    b2.append((float(np.mean(y[m])) - float(np.mean(p[m]))) ** 2)
            if b2:
                grp_bias_ratio = float(np.sqrt(np.mean(b2)) / std_y)

        suppression_gap = float(max(0.0, 0.85 - (std_p / std_y)))
        sym_score = float(max(abs(wt_self_bias), abs(antisym_violation), link_gain))
        return {
            "link_nonlinear_gain": link_gain,
            "group_bias_ratio": grp_bias_ratio,
            "suppression_gap": suppression_gap,
            "symmetry_violation_score": sym_score,
        }

    def reformulate(
        self,
        champion: PillarProposal,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        *,
        cycle_idx: int,
        groups_screen: Optional[np.ndarray] = None,
        groups_confirm: Optional[np.ndarray] = None,
    ) -> SpecialistFeedback:
        """Propose formulation repairs strictly fit on `val_screen`."""
        y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
        p_sc = np.asarray(champion.pred_screen, dtype=np.float64).ravel()
        p_cf = np.asarray(champion.pred_confirm, dtype=np.float64).ravel()
        proposals: List[PillarProposal] = []

        # 1. Domain symmetry hook (exact antisymmetry / zero WT self-bias)
        if self.symmetry_hook is not None:
            prop_sym = self.symmetry_hook(champion, X_screen, y_sc, X_confirm)
            prop_sym.role = "2C_symmetry_loss"
            proposals.append(prop_sym)

        # 2. Bounded asymptotically-linear monotone link recalibration:
        #    g(p) = w0 + w1*pn + w2*tanh(0.5*pn) + w3*asinh(pn), shrunk toward identity via Huber-IRLS
        #    with strict monotonicity guard on [-5, 5] (replaces unbounded pn^3 OOD blowup bug!).
        mu_p = float(np.mean(p_sc))
        sd_p = float(np.std(p_sc)) + 1e-8

        def _basis(pv: np.ndarray) -> np.ndarray:
            pn = (pv - mu_p) / sd_p
            return np.column_stack([
                np.ones(len(pn), dtype=np.float64),
                pn,
                np.tanh(0.5 * pn),
                np.arcsinh(pn),
            ])

        Phi_sc = _basis(p_sc)
        w_id = np.array([mu_p, sd_p, 0.0, 0.0], dtype=np.float64)
        Pen = np.diag([1.0, 1.0, 10.0, 10.0])
        huber_delta = max(1.5 * 1.4826 * float(np.median(np.abs(y_sc - p_sc - float(np.median(y_sc - p_sc))))), 0.5)
        sw = np.ones(len(y_sc), dtype=np.float64)
        w_nl = w_id.copy()
        for _ in range(6):
            Phi_w = Phi_sc * sw[:, None]
            w_nl = np.linalg.solve(Phi_w.T @ Phi_sc + Pen, Phi_w.T @ y_sc + Pen @ w_id)
            r_nl = y_sc - Phi_sc @ w_nl
            sw = 1.0 / np.maximum(1.0, np.abs(r_nl) / huber_delta)
        # Strict monotonicity check on [-5, 5]; fall back cleanly to identity if non-monotone
        grid = np.linspace(-5.0, 5.0, 101)
        dg = w_nl[1] + 0.5 * w_nl[2] * (1.0 / np.cosh(0.5 * grid) ** 2) + w_nl[3] / np.sqrt(1.0 + grid ** 2)
        if float(np.min(dg)) < 0.0:
            w_nl = w_id.copy()
        nl_sc = Phi_sc @ w_nl
        nl_cf = _basis(p_cf) @ w_nl

        pred_fn_nl = None
        if champion.predictor_fn is not None:
            def _fn_nl(X_in: np.ndarray, base=champion.predictor_fn, ww=w_nl, mp=mu_p, sp=sd_p) -> np.ndarray:
                pv = np.asarray(base(X_in), dtype=np.float64).ravel()
                pn = (pv - mp) / sp
                return ww[0] + ww[1] * pn + ww[2] * np.tanh(0.5 * pn) + ww[3] * np.arcsinh(pn)
            pred_fn_nl = _fn_nl

        proposals.append(
            PillarProposal(
                name=f"Formulation_LinkRecal_c{cycle_idx}",
                role="2C_symmetry_loss",
                pred_screen=nl_sc,
                pred_confirm=nl_cf,
                sigma_screen=champion.sigma_screen,
                sigma_confirm=champion.sigma_confirm,
                n_params=int(champion.n_params) + 4,
                struct_bits=float(champion.struct_bits) + 6.0,
                n_candidates_searched=2,
                predictor_fn=pred_fn_nl,
                sigma_fn=champion.sigma_fn,
                adversary_rbb_r2=champion.adversary_rbb_r2,
                provenance={"source": "formulation_bounded_odd_link", "base": champion.name, "weights": [round(float(x), 4) for x in w_nl]},
            )
        )

        # 3. Group-mean / affine nuisance shift correction (only if group metadata is shared or global intercept)
        # Note: on unseen groups, global affine debiasing fixes assay offset without peeking at group labels!
        A_aff = np.column_stack([np.ones(len(p_sc)), p_sc])
        w_aff, *_ = np.linalg.lstsq(A_aff, y_sc, rcond=None)
        aff_sc = w_aff[0] + w_aff[1] * p_sc
        aff_cf = w_aff[0] + w_aff[1] * p_cf
        pred_fn_aff = None
        if champion.predictor_fn is not None:
            b_a, s_a = float(w_aff[0]), float(w_aff[1])
            pred_fn_aff = lambda X_in, base=champion.predictor_fn, b=b_a, s=s_a: b + s * np.asarray(base(X_in), dtype=np.float64).ravel()

        proposals.append(
            PillarProposal(
                name=f"Formulation_AffineDebias_c{cycle_idx}",
                role="2C_symmetry_loss",
                pred_screen=aff_sc,
                pred_confirm=aff_cf,
                sigma_screen=champion.sigma_screen,
                sigma_confirm=champion.sigma_confirm,
                n_params=int(champion.n_params) + 2,
                struct_bits=float(champion.struct_bits) + 3.0,
                n_candidates_searched=2,
                predictor_fn=pred_fn_aff,
                sigma_fn=champion.sigma_fn,
                adversary_rbb_r2=champion.adversary_rbb_r2,
                provenance={"source": "formulation_affine_debias", "base": champion.name, "intercept": round(float(w_aff[0]), 4), "slope": round(float(w_aff[1]), 4)},
            )
        )

        return SpecialistFeedback(
            specialist_name="FormulationSpecialist",
            action_type="formulation",
            action_cost=self.action_cost,
            proposals=proposals,
            counterexample_summary=f"Proposed {len(proposals)} formulation repairs on {champion.name}.",
            needs_escalation=False,
        )


class ParetoParentConsolidator:
    """Reversible Parent Consolidator with Leave-One-Out Ablation & Multi-Objective Pareto Frontier.

    Operationalizes Lean `HASADirectingTheory` Theorems 7–8:
      1. Fits joint consolidation across distinct accepted specialist proposals (`convex` & `contrast_ridge`).
      2. **Leave-One-Out (LOO) Ablation:** removes each contribution in turn; if dropping component `k`
         improves or ties confirmed loss with lower description length, permanently prunes `k` and retests
         the simpler model!
      3. Retains distinct Pareto options (`best_accuracy`, `best_interpretable`, `best_catastrophic_resistance`).
    """

    def __init__(self, *, action_cost: float = 0.50, ridge_alpha: float = 1e-2) -> None:
        self.action_cost = float(action_cost)
        self.ridge_alpha = float(ridge_alpha)

    def _make_joint(
        self,
        members: Sequence[PillarProposal],
        y_screen: np.ndarray,
        *,
        mode: str,
        name: str,
    ) -> PillarProposal:
        ps_list = [np.asarray(m.pred_screen, dtype=np.float64).ravel() for m in members]
        pc_list = [np.asarray(m.pred_confirm, dtype=np.float64).ravel() for m in members]
        f_sc, f_cf, w_v, b0 = fit_convex_or_contrast_fusion(
            y_screen, ps_list, pc_list, mode=mode, ridge_alpha=self.ridge_alpha
        )

        pred_fn = None
        if all(m.predictor_fn is not None for m in members):
            fns = [m.predictor_fn for m in members]

            def _fn(X_in: np.ndarray, fl=fns, wv=w_v, bv=b0) -> np.ndarray:
                P = np.column_stack([np.asarray(fn(X_in), dtype=np.float64).ravel() for fn in fl])  # type: ignore[misc]
                return bv + P @ wv

            pred_fn = _fn

        # Inherit physical uncertainty sigma from first specialist that provides one (e.g., Crystal ASA)
        sig_sc = next((m.sigma_screen for m in members if m.sigma_screen is not None), None)
        sig_cf = next((m.sigma_confirm for m in members if m.sigma_confirm is not None), None)
        sig_fn = next((m.sigma_fn for m in members if m.sigma_fn is not None), None)

        return PillarProposal(
            name=name,
            role="3_consolidate",
            pred_screen=f_sc,
            pred_confirm=f_cf,
            sigma_screen=sig_sc,
            sigma_confirm=sig_cf,
            n_params=int(sum(m.n_params for m in members) + len(members) + (1 if mode == "contrast_ridge" else 0)),
            struct_bits=float(max(m.struct_bits for m in members) + 3.0 * len(members)),
            n_candidates_searched=max(1, len(members)),
            predictor_fn=pred_fn,
            sigma_fn=sig_fn,
            provenance={
                "source": f"parent_consolidation_{mode}",
                "members": [m.name for m in members],
                "weights": [round(float(x), 4) for x in w_v],
                "intercept": round(float(b0), 6),
            },
        )

    def consolidate_and_ablate(
        self,
        candidates: Sequence[PillarProposal],
        y_screen: np.ndarray,
        gatekeeper: Tier0Gatekeeper,
        *,
        cycle_idx: int,
        groups_screen: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[PillarProposal, CandidateEvaluation]], ParetoPortfolio]:
        """Consolidate proposals, run LOO ablation to prune deadweight, and return Pareto portfolio.

        When `groups_screen` is provided (>= 2 unique groups), internal 2-fold CV splits strictly
        across disjoint groups/clusters (preventing F17 row-parity cluster leakage).
        """
        y_sc = np.asarray(y_screen, dtype=np.float64).ravel()
        evaluated: List[Tuple[PillarProposal, CandidateEvaluation]] = []
        pruned_names: List[str] = []

        # Deduplicate by name, keep up to top 4 distinct proposals by val_screen MSE
        uniq: Dict[str, PillarProposal] = {p.name: p for p in candidates}
        active: List[PillarProposal] = sorted(
            uniq.values(),
            key=lambda p: float(np.mean((y_sc - np.asarray(p.pred_screen, dtype=np.float64).ravel()) ** 2)),
        )[:4]

        if len(active) >= 2:
            # 1. Fit full joint consolidation (contrast_ridge & convex) and pick better screen mode
            joint_r = self._make_joint(active, y_sc, mode="contrast_ridge", name=f"Parent_Joint_c{cycle_idx}")
            joint_c = self._make_joint(active, y_sc, mode="convex", name=f"Parent_Convex_c{cycle_idx}")
            best_mode = (
                "contrast_ridge"
                if float(np.mean((y_sc - joint_r.pred_screen) ** 2)) <= float(np.mean((y_sc - joint_c.pred_screen) ** 2))
                else "convex"
            )
            cur_members = list(active)

            # 2. Iterative Leave-One-Out (LOO) Ablation via 2-fold internal CV strictly on val_screen
            # (zero val_confirm peeking!). Uses group-disjoint folds whenever groups_screen is provided!
            n_sc = len(y_sc)
            if groups_screen is not None:
                g_arr = np.asarray(groups_screen).ravel()
                uniq_g = np.unique(g_arr) if len(g_arr) == n_sc else np.array([])
                if len(uniq_g) >= 2:
                    g_even = set(uniq_g[0::2].tolist())
                    m_even = np.array([g in g_even for g in g_arr], dtype=bool)
                    m_odd = ~m_even
                else:
                    m_even = (np.arange(n_sc) % 2) == 0
                    m_odd = ~m_even
            else:
                m_even = (np.arange(n_sc) % 2) == 0
                m_odd = ~m_even

            def _cv_screen_mse(members: Sequence[PillarProposal]) -> float:
                if len(members) == 1:
                    p1 = np.asarray(members[0].pred_screen, dtype=np.float64).ravel()
                    if best_mode == "convex":
                        return float(np.mean((y_sc - p1) ** 2))
                    # Match affine calibration degrees of freedom fairly via 2-fold CV
                    _, p_o, _, _ = fit_convex_or_contrast_fusion(y_sc[m_even], [p1[m_even]], [p1[m_odd]], mode="contrast_ridge", ridge_alpha=self.ridge_alpha)
                    _, p_e, _, _ = fit_convex_or_contrast_fusion(y_sc[m_odd], [p1[m_odd]], [p1[m_even]], mode="contrast_ridge", ridge_alpha=self.ridge_alpha)
                    return 0.5 * (float(np.mean((y_sc[m_odd] - p_o) ** 2)) + float(np.mean((y_sc[m_even] - p_e) ** 2)))
                ps_all = [np.asarray(m.pred_screen, dtype=np.float64).ravel() for m in members]
                _, po, _, _ = fit_convex_or_contrast_fusion(
                    y_sc[m_even], [p[m_even] for p in ps_all], [p[m_odd] for p in ps_all], mode=best_mode, ridge_alpha=self.ridge_alpha
                )
                _, pe, _, _ = fit_convex_or_contrast_fusion(
                    y_sc[m_odd], [p[m_odd] for p in ps_all], [p[m_even] for p in ps_all], mode=best_mode, ridge_alpha=self.ridge_alpha
                )
                return 0.5 * (float(np.mean((y_sc[m_odd] - po) ** 2)) + float(np.mean((y_sc[m_even] - pe) ** 2)))

            while len(cur_members) >= 2:
                full_cv_mse = _cv_screen_mse(cur_members)
                worst_idx = None
                # Prune member if removing it keeps CV MSE within 1.5% while lowering description length (Lean Thm 8!)
                best_loo_mse = full_cv_mse * 1.015
                for idx in range(len(cur_members)):
                    sub = [m for k, m in enumerate(cur_members) if k != idx]
                    sub_mse = _cv_screen_mse(sub)
                    if sub_mse <= best_loo_mse:
                        best_loo_mse = sub_mse
                        worst_idx = idx
                if worst_idx is not None:
                    pruned_names.append(cur_members[worst_idx].name)
                    cur_members.pop(worst_idx)
                else:
                    break

            # 3. Gate surviving simplified joint model(s) on untouched val_confirm via Tier 0!
            if len(cur_members) >= 2:
                for mode, tag in ((best_mode, "PrunedJoint"), ("convex" if best_mode != "convex" else "contrast_ridge", "AltJoint")):
                    prop = self._make_joint(cur_members, y_sc, mode=mode, name=f"Parent_{tag}_c{cycle_idx}")
                    prop.provenance["pruned_by_loo"] = list(pruned_names)
                    ev = gatekeeper.evaluate_and_gate(prop, cycle_idx=cycle_idx)
                    evaluated.append((prop, ev))
            elif len(cur_members) == 1:
                # LOO proved a single simpler specialist beat or matched the ensemble!
                ev = gatekeeper.evaluate_and_gate(cur_members[0], cycle_idx=cycle_idx, require_beat_champion=False)
                evaluated.append((cur_members[0], ev))

        # Build Pareto portfolio across all evaluated proposals + prior accepted candidates
        pool: List[Tuple[PillarProposal, CandidateEvaluation]] = list(evaluated)
        ev_by_name = {ev.proposal_name: ev for ev in gatekeeper.history}
        for p in active:
            if p.name in ev_by_name and not any(x[0].name == p.name for x in pool):
                pool.append((p, ev_by_name[p.name]))

        # Filter to clean / non-hard-blocked items (fallback to all if none)
        clean_pool = [
            (p, ev) for p, ev in pool
            if not any(r.startswith("overfit_hard_block") for r in ev.rejection_reasons)
        ] or pool

        portfolio = ParetoPortfolio(pruned_by_loo=pruned_names)
        if clean_pool:
            portfolio.best_accuracy = min(clean_pool, key=lambda x: x[1].confirm_mae)
            portfolio.best_catastrophic_resistance = max(
                clean_pool, key=lambda x: (x[1].confirm_cat_resistance, -x[1].confirm_mae)
            )
            # Best interpretable: lowest struct_bits among models within 15% of best accuracy MAE
            best_mae = portfolio.best_accuracy[1].confirm_mae
            near_best = [x for x in clean_pool if x[1].confirm_mae <= best_mae * 1.15 + 1e-6] or clean_pool
            portfolio.best_interpretable = min(near_best, key=lambda x: (x[0].struct_bits, x[0].n_params, x[1].confirm_mae))
            portfolio.all_frontier_names = sorted({
                portfolio.best_accuracy[0].name,
                portfolio.best_catastrophic_resistance[0].name,
                portfolio.best_interpretable[0].name,
            })

        return evaluated, portfolio
