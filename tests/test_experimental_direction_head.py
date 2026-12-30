"""Unit tests for `san.hasa.ExperimentalDirectionHead` (marginal data-type utility & wide > wedge)."""
from __future__ import annotations

from san.hasa import (
    DataTypeSpec,
    ExperimentalDirectionHead,
    ModelDiagnosticsForExperiment,
)


def _sample_catalogue() -> list[DataTypeSpec]:
    return [
        DataTypeSpec(
            name="Unseen_Natural_Folds_DMS",
            modality="unseen_natural_folds",
            description="Wide cDNA proteolysis DMS across diverse unseen natural Pfam domains",
            unit_label="protein_domains",
            unit_cost_usd=2_500.0,
            setup_cost_usd=5_000.0,
            cycle_days=21.0,
            current_coverage=15.0,
            half_saturation=12.0,
            snr_per_unit=1.1,
            diagnostic_affinities={"scaffold_generalization_gap": 1.0, "representation_ceiling": 0.7, "buried_core_tail_risk": 0.6},
            orthogonality_group="fold_diversity",
        ),
        DataTypeSpec(
            name="Double_Mutant_Antisym_Cycles",
            modality="double_mutant_cycles",
            description="Paired double-mutant thermodynamic cycles testing antisymmetry & stabilizing epistasis",
            unit_label="cycle_panels",
            unit_cost_usd=3_000.0,
            setup_cost_usd=6_000.0,
            cycle_days=21.0,
            current_coverage=2.0,
            half_saturation=8.0,
            snr_per_unit=1.3,
            diagnostic_affinities={"antisymmetry_gap": 1.0, "stabilizing_blindness": 0.9, "within_table_epistasis": 0.7},
            orthogonality_group="thermodynamic_symmetry",
        ),
        DataTypeSpec(
            name="Cellular_aPCA_3D_Paired",
            modality="orthogonal_cellular_assay",
            description="Cellular abundance (aPCA/VAMP-seq) paired with 3D structures to separate folding from degrons",
            unit_label="human_domains",
            unit_cost_usd=3_500.0,
            setup_cost_usd=7_000.0,
            cycle_days=28.0,
            current_coverage=5.0,
            half_saturation=10.0,
            snr_per_unit=1.0,
            diagnostic_affinities={"cross_assay_transfer_gap": 1.0, "missing_3d_context": 0.8},
            orthogonality_group="assay_orthogonality",
        ),
        DataTypeSpec(
            name="HighRes_Thermal_DSC_Core",
            modality="orthogonal_calorimetry",
            description="Orthogonal thermal calorimetry (DSC/CD) on buried-core catastrophic-error outliers",
            unit_label="variant_panels",
            unit_cost_usd=4_000.0,
            setup_cost_usd=5_000.0,
            cycle_days=21.0,
            current_coverage=1.0,
            half_saturation=6.0,
            snr_per_unit=1.5,
            diagnostic_affinities={"buried_core_tail_risk": 1.0, "representation_ceiling": 0.8},
            orthogonality_group="calorimetry_tails",
        ),
    ]


def test_wide_active_learning_strictly_beats_popper_wedge_both_budgeted_and_unconstrained() -> None:
    """Empirical verification of MetaLearningTheory.lean Thm 3: wide balanced allocation beats narrow wedge."""
    head = ExperimentalDirectionHead(_sample_catalogue())
    diag = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=0.45,
        adversary_rbb_r2=0.03,
        catastrophic_error_rate=0.025,
        buried_core_cat_rate=0.045,
        antisymmetry_violation=0.65,
        positive_effect_blindness=0.40,
        scaffold_familiarity_gap=0.12,
        cross_assay_gap=0.55,
        missing_3d_structure_frac=0.60,
    )

    plan_uncon = head.plan_unconstrained(diag)
    assert plan_uncon.n_distinct_modalities >= 3
    assert plan_uncon.total_expected_eig_bits > plan_uncon.popper_wedge_baseline_eig_bits * 1.30
    assert plan_uncon.wide_over_wedge_ratio > 1.30

    plan_100k = head.plan_with_budget(diag, budget_usd=100_000.0)
    assert plan_100k.total_cost_usd <= 100_000.0 + 1e-6
    assert plan_100k.n_distinct_modalities >= 2
    assert plan_100k.total_expected_eig_bits > plan_100k.popper_wedge_baseline_eig_bits

    plan_250k = head.plan_with_budget(diag, budget_usd=250_000.0)
    assert plan_250k.total_cost_usd <= 250_000.0 + 1e-6
    assert plan_250k.n_distinct_modalities >= 3
    assert plan_250k.total_expected_eig_bits > plan_250k.popper_wedge_baseline_eig_bits * 1.15


def test_noise_floor_triggers_zero_spend_stop_and_targeted_diagnostic_shifts_top_rank() -> None:
    """F42 stop at noise floor + diagnostic-driven marginal utility shift."""
    head = ExperimentalDirectionHead(_sample_catalogue())

    # Noise floor -> STOP ($0 spend)
    noise_diag = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=0.0,
        adversary_rbb_r2=0.0,
        catastrophic_error_rate=0.0,
        aleatoric_noise_floor_hit=True,
    )
    assert head.plan_unconstrained(noise_diag).total_cost_usd == 0.0
    assert head.plan_with_budget(noise_diag, budget_usd=50_000.0).total_cost_usd == 0.0

    # Pure antisymmetry + stabilizing blindness -> Double_Mutant_Antisym_Cycles ranks #1!
    sym_diag = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=0.30,
        adversary_rbb_r2=0.02,
        catastrophic_error_rate=0.01,
        antisymmetry_violation=0.90,
        positive_effect_blindness=0.80,
    )
    ranked_sym = head.rank_data_types(sym_diag)
    assert ranked_sym[0].name == "Double_Mutant_Antisym_Cycles"

    # Pure cross-assay + missing 3D gap -> Cellular_aPCA_3D_Paired ranks #1!
    assay_diag = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=0.30,
        adversary_rbb_r2=0.01,
        catastrophic_error_rate=0.01,
        cross_assay_gap=0.95,
        missing_3d_structure_frac=0.90,
    )
    ranked_assay = head.rank_data_types(assay_diag)
    assert ranked_assay[0].name == "Cellular_aPCA_3D_Paired"


def test_wave0_load_existing_datasets_first_reduces_wet_lab_waste_and_oblique_proxy_wins() -> None:
    """Verify (1) Wave 0 loads existing data before wet-lab planning and shrinks residual uncertainty,
    and (2) a cheap non-orthogonal/oblique proxy projecting onto needed dimensions beats an expensive
    pure-axis assay per dollar!"""
    specs = [
        # Existing public dataset (Wave 0): nearly free, covers missing_3d_context + cross_assay_transfer_gap!
        DataTypeSpec(
            name="LOAD_AlphaFoldDB_Domainome_3D",
            modality="load_existing_3d",
            acquisition_kind="load_existing_dataset",
            description="Download existing AlphaFoldDB 3D PDBs for all 138 Domainome domains",
            unit_label="domains",
            unit_cost_usd=2.0,
            setup_cost_usd=100.0,
            cycle_days=0.2,
            current_coverage=0.0,
            half_saturation=20.0,
            snr_per_unit=1.0,
            available_existing_units=138,
            diagnostic_affinities={"missing_3d_context": 0.90, "cross_assay_transfer_gap": 0.55},
        ),
        # Expensive "pure orthogonal" wet-lab assay on antisymmetry
        DataTypeSpec(
            name="Expensive_Pure_Antisym_Crystals",
            modality="pure_axis_expensive",
            acquisition_kind="wet_lab_experiment",
            description="Expensive pure single-axis crystallography",
            unit_label="structures",
            unit_cost_usd=12_000.0,
            setup_cost_usd=15_000.0,
            cycle_days=35.0,
            current_coverage=1.0,
            half_saturation=8.0,
            snr_per_unit=1.1,
            diagnostic_affinities={"antisymmetry_gap": 1.0},
        ),
        # Cheap OBLIQUE (non-orthogonal!) wet-lab proxy that projects onto antisymmetry + stabilizing + epistasis!
        DataTypeSpec(
            name="Cheap_Oblique_Sensitized_MultiMutant_DMS",
            modality="oblique_high_throughput_proxy",
            acquisition_kind="wet_lab_experiment",
            description="Cheap oblique multi-mutant DMS projecting onto antisymmetry + stabilizing + epistasis",
            unit_label="libraries",
            unit_cost_usd=2_200.0,
            setup_cost_usd=4_000.0,
            cycle_days=18.0,
            current_coverage=2.0,
            half_saturation=10.0,
            snr_per_unit=1.0,
            diagnostic_affinities={"antisymmetry_gap": 0.70, "stabilizing_blindness": 0.80, "within_table_epistasis": 0.65},
        ),
    ]
    head = ExperimentalDirectionHead(specs)
    diag = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=0.40,
        adversary_rbb_r2=0.05,
        catastrophic_error_rate=0.02,
        antisymmetry_violation=0.80,
        positive_effect_blindness=0.75,
        cross_assay_gap=0.70,
        missing_3d_structure_frac=0.90,
    )

    plan = head.plan_with_budget(diag, budget_usd=50_000.0, load_existing_first=True)
    # Wave 0 MUST load the existing dataset first and dramatically shrink missing_3d_context uncertainty
    # (near the theoretical rank-1 oblique Sherman-Morrison floor!)
    w0 = [a for a in plan.allocations if a.wave == 0]
    assert len(w0) == 1 and w0[0].name == "LOAD_AlphaFoldDB_Domainome_3D"
    assert plan.residual_axis_uncertainty_after_wave0["missing_3d_context"] < 0.35 * plan.residual_axis_uncertainty_before["missing_3d_context"]

    # On remaining wet-lab budget, the cheap OBLIQUE multi-axis proxy MUST beat the expensive single-axis assay!
    w1 = [a for a in plan.allocations if a.wave == 1]
    assert len(w1) >= 1 and w1[0].name == "Cheap_Oblique_Sensitized_MultiMutant_DMS"

