"""Load-First + Oblique-Projection Wide Active-Learning Biophysics Plans (`run_biophysics_experimental_plan.py`).

Operationalizes two key scientific principles via `san.hasa.ExperimentalDirectionHead`:
  1. **Wave 0 — Load Existing Public Datasets FIRST:** Loading existing datasets sits in the exact
     same D-optimal information-acquisition space as wet-lab experiments at ~100–1000x lower cost
     and sub-day latency, shrinking posterior covariance `Σ` BEFORE planning a single wet-lab dollar!
  2. **Exact Non-Orthogonal (Oblique) Matrix Projection:** Uses the Matrix Determinant Lemma
     `ΔI_m(Δn | Σ) = log2(1 + Δn * p_m * v_m^T Σ v_m)` with Sherman–Morrison updates so cheap
     oblique proxies (e.g., sensitized multi-mutant DMS, ProteinGym VAMP-seq) win whenever they
     project onto unresolved dimensions, while redundant overlap is automatically discounted!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from san.hasa import (
    DataTypeSpec,
    ExperimentalDirectionHead,
    ModelDiagnosticsForExperiment,
)

RESULTS_OUT = REPO_ROOT / "results" / "biophysics_experimental_direction_plans.json"


def build_current_oblique_baseline_datasets() -> list[DataTypeSpec]:
    """What our current biophysics model was ALREADY trained on (oblique/confounded baseline data!).

    Conditioning Σ_0 on these exposes exact off-diagonal confounds (e.g., protease stability vs.
    3D core relaxation, cellular aPCA abundance vs. scaffold transfer) BEFORE Wave 0 even starts!
    """
    return [
        DataTypeSpec(
            name="CURRENT_01_MegaScale_Proteolysis_Train",
            modality="current_megascale_proteolysis",
            acquisition_kind="load_existing_dataset",
            description="Already-trained Rocklin MegaScale single-mutant cDNA proteolysis (oblique: mixes folding ΔΔG, within-table epistasis & protease cleavage accessibility).",
            unit_label="domains",
            unit_cost_usd=0.0,
            half_saturation=35.0,
            snr_per_unit=1.0,
            available_existing_units=120,
            diagnostic_affinities={
                "within_table_epistasis": 0.65,
                "representation_ceiling": 0.45,
                "buried_core_tail_risk": 0.35,
            },
        ),
        DataTypeSpec(
            name="CURRENT_02_Domainome_aPCA_Train",
            modality="current_domainome_apca",
            acquisition_kind="load_existing_dataset",
            description="Already-trained Lehner Domainome 1.0 aPCA abundance screens (oblique: mixes folding ΔΔG with cellular expression/degron stability).",
            unit_label="domains",
            unit_cost_usd=0.0,
            half_saturation=40.0,
            snr_per_unit=0.90,
            available_existing_units=60,
            diagnostic_affinities={
                "cross_assay_transfer_gap": 0.70,
                "scaffold_generalization_gap": 0.65,
            },
        ),
    ]


def build_biophysics_full_catalogue() -> list[DataTypeSpec]:
    """5 existing public datasets (Wave 0) + 8 wet-lab experiment types (Wave 1, oblique + targeted)."""
    existing_datasets = [
        DataTypeSpec(
            name="LOAD_01_AlphaFoldDB_Domainome_3D_PDBs",
            modality="load_alphafold_domainome_3d",
            acquisition_kind="load_existing_dataset",
            description="Fetch existing AlphaFoldDB 3D structures for all 138 unseen Domainome 1.0 human domains.",
            unit_label="domain_pdbs",
            unit_cost_usd=1.0,
            setup_cost_usd=100.0,
            cycle_days=0.2,
            current_coverage=0.0,
            half_saturation=30.0,
            snr_per_unit=0.95,
            available_existing_units=138,
            diagnostic_affinities={
                "missing_3d_context": 0.70,
                "cross_assay_transfer_gap": 0.50,
                "representation_ceiling": 0.30,
            },
        ),
        DataTypeSpec(
            name="LOAD_02_MegaScale_DoubleMutant_Epistasis",
            modality="load_megascale_double_mutants",
            acquisition_kind="load_existing_dataset",
            description="Load published Rocklin MegaScale double-mutant subset (oblique projection onto epistasis, antisymmetry & stabilizing tails).",
            unit_label="domain_sets",
            unit_cost_usd=5.0,
            setup_cost_usd=150.0,
            cycle_days=0.3,
            current_coverage=0.0,
            half_saturation=15.0,
            snr_per_unit=1.10,
            available_existing_units=25,
            diagnostic_affinities={
                "within_table_epistasis": 0.85,
                "antisymmetry_gap": 0.65,
                "stabilizing_blindness": 0.65,
            },
        ),
        DataTypeSpec(
            name="LOAD_03_RCSB_PDB_Mutant_Xtal_Pairs",
            modality="load_rcsb_mutant_xtal_pairs",
            acquisition_kind="load_existing_dataset",
            description="Mine existing high-res (<1.8 Å) WT/mutant PDB crystal pairs + conserved water shells (oblique structural relaxation).",
            unit_label="crystal_pair_clusters",
            unit_cost_usd=6.0,
            setup_cost_usd=300.0,
            cycle_days=0.5,
            current_coverage=0.0,
            half_saturation=25.0,
            snr_per_unit=0.90,
            available_existing_units=40,
            diagnostic_affinities={
                "missing_3d_context": 0.80,
                "buried_core_tail_risk": 0.60,
                "representation_ceiling": 0.65,
            },
        ),
        DataTypeSpec(
            name="LOAD_04_FireProtDB_ProTherm_Ssym_Calorimetry",
            modality="load_calorimetry_reverse_curated",
            acquisition_kind="load_existing_dataset",
            description="Load homology-deduplicated FireProtDB / ProThermDB / Ssym thermal calorimetry & reverse-mutation benchmarks.",
            unit_label="curated_protein_sets",
            unit_cost_usd=8.0,
            setup_cost_usd=200.0,
            cycle_days=0.5,
            current_coverage=2.0,
            half_saturation=15.0,
            snr_per_unit=1.00,
            available_existing_units=20,
            diagnostic_affinities={
                "buried_core_tail_risk": 0.70,
                "antisymmetry_gap": 0.55,
                "scaffold_generalization_gap": 0.45,
            },
        ),
        DataTypeSpec(
            name="LOAD_05_ProteinGym_VAMPseq_Oblique_DMS",
            modality="load_proteingym_vamp_oblique",
            acquisition_kind="load_existing_dataset",
            description="Load public ProteinGym VAMP-seq / stability-correlated human DMS (non-orthogonal oblique projection onto cellular gauge & natural folds).",
            unit_label="human_dms_assays",
            unit_cost_usd=8.0,
            setup_cost_usd=200.0,
            cycle_days=0.5,
            current_coverage=0.0,
            half_saturation=18.0,
            snr_per_unit=0.85,
            available_existing_units=25,
            diagnostic_affinities={
                "cross_assay_transfer_gap": 0.75,
                "scaffold_generalization_gap": 0.70,
                "stabilizing_blindness": 0.40,
            },
        ),
    ]

    wet_lab = [
        DataTypeSpec(
            name="WET_1_Reverse_And_DoubleMutant_Cycles",
            modality="double_mutant_antisym_cycles",
            acquisition_kind="wet_lab_experiment",
            description="New paired forward+reverse mutations & double-mutant thermodynamic cycles across unseen natural folds.",
            unit_label="domain_cycle_libraries",
            unit_cost_usd=3_500.0,
            setup_cost_usd=8_000.0,
            cycle_days=21.0,
            current_coverage=3.0,
            half_saturation=10.0,
            snr_per_unit=1.35,
            max_units_per_wave=24,
            diagnostic_affinities={
                "antisymmetry_gap": 0.95,
                "stabilizing_blindness": 0.90,
                "within_table_epistasis": 0.85,
                "representation_ceiling": 0.45,
            },
        ),
        DataTypeSpec(
            name="WET_2_Oblique_Sensitized_MultiMutant_DMS",
            modality="oblique_sensitized_dms",
            acquisition_kind="wet_lab_experiment",
            description="Cheap oblique high-throughput DMS on partially destabilized natural folds (ΔG ≈ −1.5): projects across stabilizing tails, antisymmetry, epistasis & natural folds simultaneously!",
            unit_label="sensitized_domain_screens",
            unit_cost_usd=2_400.0,
            setup_cost_usd=5_000.0,
            cycle_days=21.0,
            current_coverage=2.0,
            half_saturation=10.0,
            snr_per_unit=1.25,
            max_units_per_wave=30,
            diagnostic_affinities={
                "stabilizing_blindness": 0.95,
                "antisymmetry_gap": 0.70,
                "within_table_epistasis": 0.65,
                "scaffold_generalization_gap": 0.60,
                "representation_ceiling": 0.45,
            },
        ),
        DataTypeSpec(
            name="WET_3_Paired_Cellular_aPCA_Plus_InVitro_dG",
            modality="paired_cross_assay_cellular",
            acquisition_kind="wet_lab_experiment",
            description="Exact same human domains measured in BOTH cellular aPCA/VAMP-seq AND in-vitro proteolysis (cleanly breaks folding vs. degron gauge).",
            unit_label="paired_human_domains",
            unit_cost_usd=4_500.0,
            setup_cost_usd=10_000.0,
            cycle_days=28.0,
            current_coverage=4.0,
            half_saturation=10.0,
            snr_per_unit=1.25,
            max_units_per_wave=20,
            diagnostic_affinities={
                "cross_assay_transfer_gap": 1.00,
                "scaffold_generalization_gap": -0.45,   # Paired aPCA − in-vitro ΔΔG directly contrasts cellular vs fold gauge!
                "representation_ceiling": 0.40,
            },
        ),
        DataTypeSpec(
            name="WET_4_Orthogonal_Calorimetry_DSC_Outliers",
            modality="orthogonal_calorimetry_tails",
            acquisition_kind="wet_lab_experiment",
            description="DSC / nanoDSF / CD melt curves strictly on highest-σ buried-core catastrophic outliers (|e| > 2 kcal/mol).",
            unit_label="variant_panels_24mut",
            unit_cost_usd=4_000.0,
            setup_cost_usd=6_000.0,
            cycle_days=18.0,
            current_coverage=2.0,
            half_saturation=8.0,
            snr_per_unit=1.45,
            max_units_per_wave=16,
            diagnostic_affinities={
                "buried_core_tail_risk": 1.00,
                "representation_ceiling": 0.70,
                "stabilizing_blindness": 0.45,
            },
        ),
        DataTypeSpec(
            name="WET_5_Mutant_Xtal_CryoEM_Rotamer_Solvent",
            modality="mutant_3d_structures_solvent",
            acquisition_kind="wet_lab_experiment",
            description="New high-res (<1.8 Å) mutant multi-conformer structures on cavity & buried-charge substitutions (directly resolves backbone relaxation & buried waters).",
            unit_label="mutant_structures",
            unit_cost_usd=6_000.0,
            setup_cost_usd=12_000.0,
            cycle_days=35.0,
            current_coverage=1.5,
            half_saturation=8.0,
            snr_per_unit=1.25,
            max_units_per_wave=12,
            diagnostic_affinities={
                "missing_3d_context": 0.95,
                "representation_ceiling": 0.90,
                "buried_core_tail_risk": 0.85,
            },
        ),
        DataTypeSpec(
            name="WET_6_HighDisagreement_Unseen_Natural_Folds",
            modality="unseen_natural_folds_dms",
            acquisition_kind="wet_lab_experiment",
            description="Wide cDNA proteolysis DMS across homology-unseen (<25% seq-id) natural Pfams selected by max 3D-vs-PLM disagreement.",
            unit_label="unseen_natural_domains",
            unit_cost_usd=2_500.0,
            setup_cost_usd=6_000.0,
            cycle_days=21.0,
            current_coverage=25.0,
            half_saturation=18.0,
            snr_per_unit=1.15,
            max_units_per_wave=40,
            diagnostic_affinities={
                "scaffold_generalization_gap": 1.00,
                "representation_ceiling": 0.70,
                "buried_core_tail_risk": 0.55,
            },
        ),
        DataTypeSpec(
            name="WET_7_More_DeNovo_MiniProtein_Proteolysis",
            modality="denovo_miniprotein_dms",
            acquisition_kind="wet_lab_experiment",
            description="More de novo designed mini-protein proteolysis (already heavily saturated in MegaScale).",
            unit_label="denovo_domains",
            unit_cost_usd=1_800.0,
            setup_cost_usd=3_000.0,
            cycle_days=14.0,
            current_coverage=180.0,
            half_saturation=25.0,
            snr_per_unit=0.90,
            max_units_per_wave=50,
            diagnostic_affinities={
                "representation_ceiling": 0.55,
                "within_table_epistasis": 0.65,
                "buried_core_tail_risk": 0.35,
            },
        ),
        DataTypeSpec(
            name="WET_8_SequenceOnly_Global_AbsDG_No3D",
            modality="mgnify_seq_only_absdg",
            acquisition_kind="wet_lab_experiment",
            description="More sequence-only global ΔG proteolysis without paired mutations or 3D structures.",
            unit_label="k_domain_batches",
            unit_cost_usd=2_000.0,
            setup_cost_usd=4_000.0,
            cycle_days=14.0,
            current_coverage=450.0,
            half_saturation=40.0,
            snr_per_unit=0.35,
            max_units_per_wave=50,
            diagnostic_affinities={
                "scaffold_generalization_gap": 0.15,
            },
        ),
    ]
    return existing_datasets + wet_lab


def main() -> None:
    current_oblique = build_current_oblique_baseline_datasets()
    head = ExperimentalDirectionHead(
        build_biophysics_full_catalogue(),
        current_data_sources=current_oblique,
    )

    # Real measured diagnostic profile for Frontier Stack (ThermoStack_Grand + H-ASA + ESM3dG / Domainome audit)
    diag_frontier = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=0.34,
        adversary_rbb_r2=0.025,
        catastrophic_error_rate=0.0145,
        buried_core_cat_rate=0.035,
        antisymmetry_violation=0.25,
        positive_effect_blindness=0.35,
        scaffold_familiarity_gap=0.11,
        cross_assay_gap=0.55,
        missing_3d_structure_frac=0.75,
    )

    # 1. Rank existing datasets FIRST, then run Wave 0 to get post-loading Σ, then rank wet-lab on residual Σ!
    rank_existing = head.rank_data_types(diag_frontier, acquisition_kind_filter="load_existing_dataset")
    rank_wet_before = head.rank_data_types(diag_frontier, acquisition_kind_filter="wet_lab_experiment")

    Sigma0, w = head._init_covariance(diag_frontier)
    targets_before = head.diagnose_oblique_targets(Sigma0, top_k=3)
    Sigma_after0, w0_allocs, w0_cost, w0_eig, w0_days = head._run_wave0_load_existing(Sigma0, w)
    targets_after0 = head.diagnose_oblique_targets(Sigma_after0, top_k=3)
    rank_wet_after = head.rank_data_types(diag_frontier, Sigma_override=Sigma_after0, acquisition_kind_filter="wet_lab_experiment")

    p_uncon = head.plan_unconstrained(diag_frontier, load_existing_first=True)
    p_50k = head.plan_with_budget(diag_frontier, 50_000.0, load_existing_first=True)
    p_150k = head.plan_with_budget(diag_frontier, 150_000.0, load_existing_first=True)
    p_500k = head.plan_with_budget(diag_frontier, 500_000.0, load_existing_first=True)

    payload = {
        "current_oblique_baseline_datasets": [c.to_dict() for c in current_oblique],
        "signals_before": diag_frontier.signal_vector(),
        "target_directions_before_wave0": [t.to_dict() for t in targets_before],
        "target_directions_after_wave0": [t.to_dict() for t in targets_after0],
        "wave0_existing_datasets_ranking": [r.to_dict() for r in rank_existing],
        "wet_lab_ranking_BEFORE_loading_existing": [r.to_dict() for r in rank_wet_before],
        "wet_lab_ranking_AFTER_loading_existing": [r.to_dict() for r in rank_wet_after],
        "unconstrained_load_first_plan": p_uncon.to_dict(),
        "budget_50k_load_first_plan": p_50k.to_dict(),
        "budget_150k_load_first_plan": p_150k.to_dict(),
        "budget_500k_load_first_plan": p_500k.to_dict(),
    }
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== SPECTRAL TARGET VECTORS & DECONFOUNDING ADVICE (FROM CURRENT OBLIQUE BASELINE DATA) ===", flush=True)
    for t in targets_before:
        print(f"  [Before Wave 0] #{t.rank} ({t.confound_kind}, λ={t.eigenvalue:.3f}, {100*t.variance_share:.1f}%): vec={t.target_vector}", flush=True)
        print(f"      Advice: {t.advice}", flush=True)
    for t in targets_after0:
        print(f"  [After  Wave 0] #{t.rank} ({t.confound_kind}, λ={t.eigenvalue:.3f}, {100*t.variance_share:.1f}%): vec={t.target_vector}", flush=True)
        print(f"      Advice: {t.advice}", flush=True)
    if p_uncon.avoid_collinear_warnings:
        print("\n=== COLLINEAR REPEAT WARNINGS ===", flush=True)
        for msg in p_uncon.avoid_collinear_warnings:
            print(f"  ! {msg}", flush=True)

    print("\n=== WAVE 0: LOAD EXISTING PUBLIC DATASETS FIRST (BEFORE ANY WET-LAB!) ===", flush=True)
    for a in w0_allocs:
        print(f"  Wave 0 | {a.name:44s} | {a.units:3d} {a.unit_label:22s} | ${a.total_cost_usd:6,.0f} | +{a.expected_eig_bits:.3f}b", flush=True)
    print(f"  --> Total Wave 0: ${w0_cost:,.0f} ({w0_days:.1f}d) harvested +{w0_eig:.2f} EIG bits!", flush=True)

    print("\n=== HOW LOADING EXISTING DATA + OBLIQUE CONDITIONING SHIFTS WET-LAB MARGINAL UTILITY ===", flush=True)
    before_map = {r.name: r for r in rank_wet_before}
    for i, r in enumerate(rank_wet_after, 1):
        rb = before_map[r.name]
        print(
            f"  #{i} {r.name:44s} | MU/$10k: {rb.marginal_utility_per_10k_usd:.4f} -> {r.marginal_utility_per_10k_usd:.4f}b "
            f"| v^T Σ v: {rb.oblique_projection_energy:.3f} -> {r.oblique_projection_energy:.3f} "
            f"| angle_eff={100*r.angle_break_efficiency:4.1f}% | drivers={r.dominant_drivers}",
            flush=True,
        )

    for nm, p in (
        ("UNCONSTRAINED", p_uncon),
        ("BUDGET_$50K", p_50k),
        ("BUDGET_$150K", p_150k),
        ("BUDGET_$500K", p_500k),
    ):
        wet_cost = p.total_cost_usd - p.wave0_loaded_cost_usd
        wet_eig = p.total_expected_eig_bits - p.wave0_loaded_eig_bits
        print(
            f"\n--- {nm}: Total=${p.total_cost_usd:,.0f} (Wave0=${p.wave0_loaded_cost_usd:,.0f} [+{p.wave0_loaded_eig_bits:.2f}b] + "
            f"Wet=${wet_cost:,.0f} [+{wet_eig:.2f}b], Wet wide/wedge={p.wide_over_wedge_ratio:.2f}x, {p.estimated_wall_days:.1f}d) ---",
            flush=True,
        )
        for a in p.allocations:
            if a.wave >= 1:
                print(
                    f"    Wave {a.wave} | {a.name:44s} | {a.units:2d} {a.unit_label:24s} | ${a.total_cost_usd:8,.0f} | +{a.expected_eig_bits:.3f}b",
                    flush=True,
                )
    print(f"\nSaved -> {RESULTS_OUT}", flush=True)


if __name__ == "__main__":
    main()
