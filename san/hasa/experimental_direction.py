"""Experimental Direction Head for ASA / H-ASA (`san.hasa.experimental_direction`).

Determines **which data type has the highest marginal utility** given the current model's
diagnostics (`r_BB`, Overfit/Memorization Detector flags, catastrophic-error strata, and
epistemic-vs-aleatoric uncertainty), and synthesizes both:
  1. **Unconstrained Experimental Plan** (cycle-optimal wide parallel multi-wave design), and
  2. **Budget-Constrained Experimental Plan** (strictly concave water-filling marginal-utility
     per dollar solver).

Theoretical Grounding (`MetaLearningTheory.lean` Thms 3 & 7; `reasoning_helper` F41/F43/F47):
  - Under strictly concave per-modality information gain
      `ΔI_m(Δn) = W_m(D) * log2(1 + (Δn / (κ_m + n_m)) * SNR_m)`,
    equalized marginal-utility-per-dollar allocation (**wide active learning**) strictly
    dominates narrow single-hypothesis **Popperian wedges** (`g(a) + g(b) < g(a+1) + g(b-1)`).
  - Never spends budget on saturated noise floors (F42) or redundant F31 echo modalities.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class DataTypeSpec:
    """Declarative specification of one candidate experimental data type / modality."""

    name: str
    modality: str                          # e.g. "unseen_natural_folds" | "double_mutant_epistasis" | "reverse_antisym_cycles" | ...
    description: str
    unit_label: str                        # e.g. "protein_dms_libraries", "mutant_pairs", "crystal_structures"
    unit_cost_usd: float                   # Marginal cost per unit (must be > 0)
    setup_cost_usd: float = 0.0            # Fixed one-time assay setup cost
    cycle_days: float = 14.0               # Wall-clock latency for one parallel batch
    current_coverage: float = 0.0          # Effective units already observed in current dataset (n_m)
    half_saturation: float = 10.0          # Concavity scale κ_m (units for ~1 bit SNR doubling)
    snr_per_unit: float = 1.0              # Measurement SNR per unit (accounts for assay noise floor!)
    max_units_per_wave: int = 50           # Physical parallel throughput cap per experimental cycle
    # Which diagnostic failure signatures this data type directly resolves (weights in [0, 1])
    diagnostic_affinities: Dict[str, float] = field(default_factory=dict)
    orthogonality_group: str = "general"   # Distinct groups receive diversity credit; same group = partial redundancy

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "description": self.description,
            "unit_label": self.unit_label,
            "unit_cost_usd": float(self.unit_cost_usd),
            "setup_cost_usd": float(self.setup_cost_usd),
            "cycle_days": float(self.cycle_days),
            "current_coverage": float(self.current_coverage),
            "half_saturation": float(self.half_saturation),
            "snr_per_unit": float(self.snr_per_unit),
            "max_units_per_wave": int(self.max_units_per_wave),
            "diagnostic_affinities": dict(self.diagnostic_affinities),
            "orthogonality_group": self.orthogonality_group,
        }


@dataclass(frozen=True)
class ModelDiagnosticsForExperiment:
    """Standardized pre-experiment diagnostic state extracted from ASA / H-ASA / Overfit Detector."""

    unexplained_epistemic_var: float       # Residual variance above irreducible aleatoric noise floor [0, 1]
    adversary_rbb_r2: float                # Within-representation nonlinear residual critic R^2 [0, 1]
    catastrophic_error_rate: float         # Fraction |e| > threshold [0, 1]
    buried_core_cat_rate: float = 0.0      # Tail error concentration in high-burial / high-epistasis strata
    antisymmetry_violation: float = 0.0    # Normalized |mean(f(A->B)+f(B->A))| / std(y)
    positive_effect_blindness: float = 0.0 # Stabilizing sign-inversion excess above 0.50 [0, 1]
    scaffold_familiarity_gap: float = 0.0  # Natural - De Novo MAE gap (kcal/mol or normalized)
    cross_assay_gap: float = 0.0           # Drop from in-vitro assay to cellular / orthogonal assay [0, 1]
    missing_3d_structure_frac: float = 0.0 # Fraction of target domains lacking high-res 3D/solvent context
    aleatoric_noise_floor_hit: bool = False
    overfit_flags: Tuple[str, ...] = ()

    def signal_vector(self) -> Dict[str, float]:
        """Map live ASA diagnostics onto normalized [0, 1] need signals for experimental direction."""
        if self.aleatoric_noise_floor_hit:
            return {k: 0.0 for k in (
                "representation_ceiling", "within_table_epistasis", "antisymmetry_gap",
                "stabilizing_blindness", "scaffold_generalization_gap", "cross_assay_transfer_gap",
                "buried_core_tail_risk", "missing_3d_context",
            )}
        epist = float(np.clip(self.unexplained_epistemic_var, 0.0, 1.0))
        rbb = float(np.clip(self.adversary_rbb_r2, 0.0, 1.0))
        # Low r_BB with high unexplained epistemic variance = representation/modality ceiling!
        repr_ceil = float(np.clip(epist * max(0.0, 1.0 - 4.0 * rbb), 0.0, 1.0))
        return {
            "representation_ceiling": repr_ceil,
            "within_table_epistasis": float(np.clip(rbb * 5.0, 0.0, 1.0)),
            "antisymmetry_gap": float(np.clip(self.antisymmetry_violation, 0.0, 1.0)),
            "stabilizing_blindness": float(np.clip(self.positive_effect_blindness, 0.0, 1.0)),
            "scaffold_generalization_gap": float(np.clip(self.scaffold_familiarity_gap * 4.0, 0.0, 1.0)),
            "cross_assay_transfer_gap": float(np.clip(self.cross_assay_gap, 0.0, 1.0)),
            "buried_core_tail_risk": float(np.clip(max(self.buried_core_cat_rate, self.catastrophic_error_rate * 2.0) * 6.0, 0.0, 1.0)),
            "missing_3d_context": float(np.clip(self.missing_3d_structure_frac, 0.0, 1.0)),
        }


@dataclass
class DataTypeUtilityScore:
    """Marginal utility ranking entry for one candidate experimental data type."""

    name: str
    modality: str
    orthogonality_group: str
    diagnostic_relevance: float            # W_m(D): how strongly current ASA failures point to this data type
    marginal_eig_first_unit: float         # Expected info gain (bits) of the VERY NEXT unit at current n_m
    marginal_utility_per_10k_usd: float    # Bits per $10k (including amortized setup if current_coverage == 0)
    dominant_drivers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "orthogonality_group": self.orthogonality_group,
            "diagnostic_relevance": round(float(self.diagnostic_relevance), 4),
            "marginal_eig_first_unit": round(float(self.marginal_eig_first_unit), 5),
            "marginal_utility_per_10k_usd": round(float(self.marginal_utility_per_10k_usd), 5),
            "dominant_drivers": list(self.dominant_drivers),
        }


@dataclass
class ExperimentalAllocation:
    """Allocated units, cost, and expected EIG for one data type inside a plan."""

    name: str
    modality: str
    units: int
    unit_label: str
    wave: int
    total_cost_usd: float
    expected_eig_bits: float
    marginal_eig_at_stop: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "modality": self.modality,
            "units": int(self.units),
            "unit_label": self.unit_label,
            "wave": int(self.wave),
            "total_cost_usd": round(float(self.total_cost_usd), 2),
            "expected_eig_bits": round(float(self.expected_eig_bits), 4),
            "marginal_eig_at_stop": round(float(self.marginal_eig_at_stop), 5),
        }


@dataclass
class ExperimentalPlan:
    """Complete wide active-learning experimental plan with explicit Popper-wedge counterfactual."""

    mode: str                              # "unconstrained_wide_parallel" | "budget_constrained_waterfilling"
    budget_usd: Optional[float]
    total_cost_usd: float
    total_expected_eig_bits: float
    n_distinct_modalities: int
    estimated_wall_days: float
    allocations: List[ExperimentalAllocation] = field(default_factory=list)
    popper_wedge_baseline_eig_bits: float = 0.0
    wide_over_wedge_eig_gain: float = 0.0
    wide_over_wedge_ratio: float = 1.0
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "budget_usd": None if self.budget_usd is None else round(float(self.budget_usd), 2),
            "total_cost_usd": round(float(self.total_cost_usd), 2),
            "total_expected_eig_bits": round(float(self.total_expected_eig_bits), 4),
            "n_distinct_modalities": int(self.n_distinct_modalities),
            "estimated_wall_days": round(float(self.estimated_wall_days), 1),
            "allocations": [a.to_dict() for a in self.allocations],
            "popper_wedge_baseline_eig_bits": round(float(self.popper_wedge_baseline_eig_bits), 4),
            "wide_over_wedge_eig_gain": round(float(self.wide_over_wedge_eig_gain), 4),
            "wide_over_wedge_ratio": round(float(self.wide_over_wedge_ratio), 4),
            "rationale": self.rationale,
        }


class ExperimentalDirectionHead:
    """Experimental Direction Head for ASA / H-ASA (`wide → think → wide`, F41/F47).

    Evaluates every candidate data type's strictly concave expected information gain
      `I_m(Δn) = W_m(D) * log2(1 + (Δn * SNR_m) / (κ_m + n_m))`,
    applies an orthogonality-group redundancy discount when two modalities measure the same
    underlying axis (F31 echo protection), and generates:
      - `rank_data_types(diag)`: marginal utility ranking of every data type,
      - `plan_unconstrained(diag)`: cycle-optimal wide parallel multi-wave plan,
      - `plan_with_budget(diag, budget_usd)`: exact concave water-filling budget plan,
        paired with a matched-budget Popper-wedge counterfactual (`wide_over_wedge_ratio`).
    """

    def __init__(
        self,
        data_types: Sequence[DataTypeSpec],
        *,
        same_group_redundancy_decay: float = 0.65,
        min_marginal_eig_bits: float = 0.01,
    ) -> None:
        self.data_types: List[DataTypeSpec] = list(data_types)
        self.same_group_redundancy_decay = float(np.clip(same_group_redundancy_decay, 0.1, 1.0))
        self.min_marginal_eig_bits = float(min_marginal_eig_bits)

    def _relevance(self, spec: DataTypeSpec, signals: Dict[str, float]) -> Tuple[float, List[str]]:
        if not spec.diagnostic_affinities:
            return 0.0, []
        weighted = []
        tot = 0.0
        for k, aff in spec.diagnostic_affinities.items():
            val = float(signals.get(k, 0.0)) * float(aff)
            tot += val
            if val > 0.05:
                weighted.append((val, k))
        weighted.sort(reverse=True)
        return float(tot), [k for _, k in weighted[:3]]

    @staticmethod
    def _concave_eig(spec: DataTypeSpec, relevance: float, delta_units: int, *, group_mult: float = 1.0) -> float:
        """Strictly concave Gaussian-SNR / Batch-EIG law (MetaLearningTheory.lean Thm 3!)."""
        if delta_units <= 0 or relevance <= 0.0:
            return 0.0
        denom = max(float(spec.half_saturation) + float(spec.current_coverage), 1e-6)
        return float(group_mult * relevance * math.log2(1.0 + (float(delta_units) * float(spec.snr_per_unit)) / denom))

    def _marginal_step_eig(
        self,
        spec: DataTypeSpec,
        relevance: float,
        cur_added: int,
        *,
        step: int = 1,
        group_mult: float = 1.0,
    ) -> float:
        return self._concave_eig(spec, relevance, cur_added + step, group_mult=group_mult) - self._concave_eig(
            spec, relevance, cur_added, group_mult=group_mult
        )

    def rank_data_types(self, diag: ModelDiagnosticsForExperiment) -> List[DataTypeUtilityScore]:
        """Rank all candidate data types by marginal utility (both per unit and per $10k)."""
        signals = diag.signal_vector()
        out: List[DataTypeUtilityScore] = []
        for spec in self.data_types:
            rel, drivers = self._relevance(spec, signals)
            eig1 = self._marginal_step_eig(spec, rel, 0, step=1)
            # Amortize setup cost across a realistic minimum pilot batch of 5 units (or max_units_per_wave)
            pilot_n = min(5, max(1, spec.max_units_per_wave))
            pilot_cost = float(spec.setup_cost_usd) + float(pilot_n) * float(spec.unit_cost_usd)
            pilot_eig = self._concave_eig(spec, rel, pilot_n)
            per_10k = float(10_000.0 * pilot_eig / max(pilot_cost, 1e-6))
            out.append(
                DataTypeUtilityScore(
                    name=spec.name,
                    modality=spec.modality,
                    orthogonality_group=spec.orthogonality_group,
                    diagnostic_relevance=rel,
                    marginal_eig_first_unit=eig1,
                    marginal_utility_per_10k_usd=per_10k,
                    dominant_drivers=drivers,
                )
            )
        out.sort(key=lambda x: (x.marginal_utility_per_10k_usd, x.marginal_eig_first_unit), reverse=True)
        return out

    def plan_unconstrained(
        self,
        diag: ModelDiagnosticsForExperiment,
        *,
        marginal_stop_bits: float = 0.015,
    ) -> ExperimentalPlan:
        """Build a cycle-optimal **Wide Parallel Multi-Wave** plan without a dollar budget cap.

        Respects the `wide → think → wide` law (F41):
          - Wave 1 launches ALL orthogonal modalities with positive marginal utility **in parallel**
            up to the knee of each concave gain curve (where marginal EIG drops below `marginal_stop_bits`),
            minimizing experimental cycle count!
          - Wave 2 reserves a targeted follow-up consolidation batch strictly on the highest-leverage
            modalities whose residual variance persists after Wave 1.
        """
        signals = diag.signal_vector()
        if diag.aleatoric_noise_floor_hit or max(signals.values(), default=0.0) <= 1e-9:
            return ExperimentalPlan(
                mode="unconstrained_wide_parallel",
                budget_usd=None,
                total_cost_usd=0.0,
                total_expected_eig_bits=0.0,
                n_distinct_modalities=0,
                estimated_wall_days=0.0,
                rationale="F42 anti-tampering: model is at irreducible aleatoric noise floor — recommend STOP ($0 spend).",
            )

        # Track how many active modalities already occupy each orthogonality group (F31 echo discount)
        ranked = self.rank_data_types(diag)
        spec_by_name = {s.name: s for s in self.data_types}
        group_counts: Dict[str, int] = {}
        allocs: List[ExperimentalAllocation] = []
        tot_cost = 0.0
        tot_eig = 0.0
        max_wave1_days = 0.0

        for item in ranked:
            spec = spec_by_name[item.name]
            g_cnt = group_counts.get(spec.orthogonality_group, 0)
            g_mult = self.same_group_redundancy_decay ** g_cnt
            rel = item.diagnostic_relevance
            # Add units until marginal EIG per unit falls below `marginal_stop_bits` or hits wave throughput cap
            units = 0
            while units < spec.max_units_per_wave:
                mg = self._marginal_step_eig(spec, rel, units, step=1, group_mult=g_mult)
                if mg < marginal_stop_bits:
                    break
                units += 1
            if units <= 0:
                continue
            group_counts[spec.orthogonality_group] = g_cnt + 1
            cost_m = float(spec.setup_cost_usd) + float(units) * float(spec.unit_cost_usd)
            eig_m = self._concave_eig(spec, rel, units, group_mult=g_mult)
            mg_stop = self._marginal_step_eig(spec, rel, units, step=1, group_mult=g_mult)
            # Wave 1: primary orthogonal screen in parallel; Wave 2: secondary same-group or follow-up refinement
            wave = 1 if g_cnt == 0 else 2
            if wave == 1:
                max_wave1_days = max(max_wave1_days, float(spec.cycle_days))
            allocs.append(
                ExperimentalAllocation(
                    name=spec.name,
                    modality=spec.modality,
                    units=units,
                    unit_label=spec.unit_label,
                    wave=wave,
                    total_cost_usd=cost_m,
                    expected_eig_bits=eig_m,
                    marginal_eig_at_stop=mg_stop,
                )
            )
            tot_cost += cost_m
            tot_eig += eig_m

        wave2_days = max((spec_by_name[a.name].cycle_days for a in allocs if a.wave == 2), default=0.0)
        est_days = max_wave1_days + wave2_days

        # Counterfactual Popper wedge: spend the EXACT SAME total dollars on ONLY the single top modality!
        wedge_eig = self._compute_popper_wedge_eig(diag, tot_cost)
        ratio = float(tot_eig / max(wedge_eig, 1e-9)) if wedge_eig > 0 else 1.0

        return ExperimentalPlan(
            mode="unconstrained_wide_parallel",
            budget_usd=None,
            total_cost_usd=tot_cost,
            total_expected_eig_bits=tot_eig,
            n_distinct_modalities=len(allocs),
            estimated_wall_days=est_days,
            allocations=allocs,
            popper_wedge_baseline_eig_bits=wedge_eig,
            wide_over_wedge_eig_gain=tot_eig - wedge_eig,
            wide_over_wedge_ratio=ratio,
            rationale=(
                f"Wide parallel multi-wave design across {len(allocs)} orthogonal modalities "
                f"(Wave 1 parallel in {max_wave1_days:.0f}d + Wave 2 refinement in {wave2_days:.0f}d): "
                f"achieves {tot_eig:.2f} EIG bits vs. {wedge_eig:.2f} bits for a matched-cost narrow Popper wedge "
                f"({ratio:.2f}x information efficiency)."
            ),
        )

    def plan_with_budget(
        self,
        diag: ModelDiagnosticsForExperiment,
        budget_usd: float,
    ) -> ExperimentalPlan:
        """Exact concave water-filling experimental plan under a hard dollar budget `budget_usd`.

        Greedily allocates each incremental unit to the data type with the highest marginal
        EIG per dollar (accounting for setup cost on first activation and orthogonality-group
        redundancy discount). Because `I_m(Δn)` is strictly concave, this automatically produces
        a **wide balanced screen** across orthogonal data types rather than a Popperian wedge!
        """
        B = max(0.0, float(budget_usd))
        signals = diag.signal_vector()
        if B <= 0.0 or diag.aleatoric_noise_floor_hit or max(signals.values(), default=0.0) <= 1e-9:
            return ExperimentalPlan(
                mode="budget_constrained_waterfilling",
                budget_usd=B,
                total_cost_usd=0.0,
                total_expected_eig_bits=0.0,
                n_distinct_modalities=0,
                estimated_wall_days=0.0,
                rationale="Noise floor reached or zero budget — recommend STOP.",
            )

        relevances = {s.name: self._relevance(s, signals)[0] for s in self.data_types}
        units_alloc: Dict[str, int] = {s.name: 0 for s in self.data_types}
        group_active: Dict[str, List[str]] = {}
        spent = 0.0

        # Water-filling marginal-EIG-per-dollar loop (handles fixed setup costs cleanly via min-pilot lookahead!)
        while True:
            rem = B - spent
            best_choice: Optional[Tuple[float, DataTypeSpec, int, float]] = None
            for spec in self.data_types:
                rel = relevances[spec.name]
                cur_u = units_alloc[spec.name]
                if rel <= 1e-9 or cur_u >= spec.max_units_per_wave:
                    continue
                # Determine orthogonality-group multiplier
                active_in_g = group_active.get(spec.orthogonality_group, [])
                if spec.name in active_in_g:
                    g_rank = active_in_g.index(spec.name)
                else:
                    g_rank = len(active_in_g)
                g_mult = self.same_group_redundancy_decay ** g_rank

                if cur_u == 0:
                    # First activation pays setup_cost: check optimal pilot amortization across small batch sizes
                    max_aff = int((rem - spec.setup_cost_usd) // max(spec.unit_cost_usd, 1e-9))
                    if max_aff < 1:
                        continue
                    best_init = None
                    for cand_u in sorted({min(c, max_aff, spec.max_units_per_wave) for c in (1, 3, 5, 8)}):
                        if cand_u < 1:
                            continue
                        c_cost = float(spec.setup_cost_usd) + float(cand_u) * float(spec.unit_cost_usd)
                        c_eig = self._marginal_step_eig(spec, rel, 0, step=cand_u, group_mult=g_mult)
                        c_eff = c_eig / max(c_cost, 1e-9)
                        if best_init is None or c_eff > best_init[0]:
                            best_init = (c_eff, cand_u, c_cost, c_eig)
                    assert best_init is not None
                    eff, step_u, step_cost, d_eig = best_init
                    if d_eig < self.min_marginal_eig_bits * step_u * 0.5:
                        continue
                    if best_choice is None or eff > best_choice[0]:
                        best_choice = (eff, spec, step_u, step_cost)
                    continue
                else:
                    if rem < spec.unit_cost_usd - 1e-9:
                        continue
                    step_u = 1
                    step_cost = float(spec.unit_cost_usd)

                d_eig = self._marginal_step_eig(spec, rel, cur_u, step=step_u, group_mult=g_mult)
                if d_eig < self.min_marginal_eig_bits * step_u * 0.5:
                    continue
                eff = d_eig / max(step_cost, 1e-9)
                if best_choice is None or eff > best_choice[0]:
                    best_choice = (eff, spec, step_u, step_cost)

            if best_choice is None:
                break
            _, chosen_spec, step_u, step_cost = best_choice
            if units_alloc[chosen_spec.name] == 0:
                group_active.setdefault(chosen_spec.orthogonality_group, []).append(chosen_spec.name)
            units_alloc[chosen_spec.name] += step_u
            spent += step_cost

        allocs: List[ExperimentalAllocation] = []
        tot_eig = 0.0
        max_days = 0.0
        for spec in self.data_types:
            u = units_alloc[spec.name]
            if u <= 0:
                continue
            g_rank = group_active[spec.orthogonality_group].index(spec.name)
            g_mult = self.same_group_redundancy_decay ** g_rank
            rel = relevances[spec.name]
            eig_m = self._concave_eig(spec, rel, u, group_mult=g_mult)
            mg_stop = self._marginal_step_eig(spec, rel, u, step=1, group_mult=g_mult)
            cost_m = float(spec.setup_cost_usd) + float(u) * float(spec.unit_cost_usd)
            allocs.append(
                ExperimentalAllocation(
                    name=spec.name,
                    modality=spec.modality,
                    units=u,
                    unit_label=spec.unit_label,
                    wave=1,
                    total_cost_usd=cost_m,
                    expected_eig_bits=eig_m,
                    marginal_eig_at_stop=mg_stop,
                )
            )
            tot_eig += eig_m
            max_days = max(max_days, float(spec.cycle_days))

        allocs.sort(key=lambda a: a.expected_eig_bits, reverse=True)
        wedge_eig = self._compute_popper_wedge_eig(diag, B)
        ratio = float(tot_eig / max(wedge_eig, 1e-9)) if wedge_eig > 0 else 1.0

        return ExperimentalPlan(
            mode="budget_constrained_waterfilling",
            budget_usd=B,
            total_cost_usd=spent,
            total_expected_eig_bits=tot_eig,
            n_distinct_modalities=len(allocs),
            estimated_wall_days=max_days,
            allocations=allocs,
            popper_wedge_baseline_eig_bits=wedge_eig,
            wide_over_wedge_eig_gain=tot_eig - wedge_eig,
            wide_over_wedge_ratio=ratio,
            rationale=(
                f"Budget-constrained concave water-filling (${spent:,.0f} / ${B:,.0f}) spread across "
                f"{len(allocs)} parallel modalities: yields {tot_eig:.2f} EIG bits vs. {wedge_eig:.2f} bits "
                f"for spending the same ${B:,.0f} on a narrow single-axis Popper wedge ({ratio:.2f}x gain)."
            ),
        )

    def _compute_popper_wedge_eig(self, diag: ModelDiagnosticsForExperiment, budget_usd: float) -> float:
        """Best possible single-modality narrow Popperian wedge under the identical dollar budget."""
        signals = diag.signal_vector()
        best_single = 0.0
        for spec in self.data_types:
            rel, _ = self._relevance(spec, signals)
            if rel <= 0.0 or budget_usd < spec.setup_cost_usd + spec.unit_cost_usd:
                continue
            max_u = min(
                spec.max_units_per_wave * 4,  # even letting a narrow wedge drill 4x deeper into 1 axis!
                int((budget_usd - spec.setup_cost_usd) // max(spec.unit_cost_usd, 1e-9)),
            )
            eig = self._concave_eig(spec, rel, max_u, group_mult=1.0)
            if eig > best_single:
                best_single = eig
        return float(best_single)
