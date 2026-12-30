"""Generate Concrete Biophysics Experimental Plans (Unconstrained & Budget-Constrained)
Directly Conditioned on Our Real MegaScale / Domainome / ThermoStack-SAN / SAN 40p Diagnostics.

Demonstrates `san.hasa.ExperimentalDirectionHead` operationalizing:
  - Marginal utility ranking across 8 realistic protein-biophysics data types
  - Wide parallel active learning (`wide → think → wide`, F41/F47) vs. Popper-style narrow wedges
    (`MetaLearningTheory.lean` Theorem 3)
  - Separate plans for BOTH:
      (A) Frontier Multi-Pillar Stack (`ThermoStack_Grand + H-ASA`, already 0.499 Disj18 MAE, 0 flags)
      (B) Compact Autonomous Crystal Stack (`SAN 40p`, 0.616 Disj18 MAE, 3 symmetry/prior flags)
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


def build_biophysics_data_catalogue() -> list[DataTypeSpec]:
    """8 concrete biophysical data types with realistic assay costs, cycle times, and current coverage."""
    return [
        DataTypeSpec(
            name="1_Reverse_And_DoubleMutant_Cycles",
            modality="double_mutant_antisym_cycles",
            description=(
                "High-throughput cDNA proteolysis / display on paired forward+reverse mutations and "
                "all-pairs double-mutant thermodynamic cycles (breaks WT-optimality bias & exposes epistasis)."
            ),
            unit_label="domain_cycle_libraries",
            unit_cost_usd=3_500.0,
            setup_cost_usd=8_000.0,
            cycle_days=21.0,
            current_coverage=3.0,     # Very sparse in MegaScale (mostly single WT->mut)!
            half_saturation=10.0,
            snr_per_unit=1.35,
            max_units_per_wave=24,
            diagnostic_affinities={
                "antisymmetry_gap": 1.0,
                "stabilizing_blindness": 0.95,
                "within_table_epistasis": 0.85,
                "representation_ceiling": 0.45,
            },
            orthogonality_group="thermodynamic_symmetry_epistasis",
        ),
        DataTypeSpec(
            name="2_HighDisagreement_Unseen_Natural_Folds",
            modality="unseen_natural_folds_dms",
            description=(
                "Wide cDNA proteolysis DMS across structurally diverse, homology-unseen (<25% seq-id) "
                "natural Pfam domains selected by maximum cross-pillar disagreement (3D vs PLM) & physical sigma."
            ),
            unit_label="unseen_natural_domains",
            unit_cost_usd=2_500.0,
            setup_cost_usd=6_000.0,
            cycle_days=21.0,
            current_coverage=25.0,    # Moderate coverage in MegaScale (~200 domains, heavily de-novo skewed)
            half_saturation=18.0,
            snr_per_unit=1.15,
            max_units_per_wave=40,
            diagnostic_affinities={
                "scaffold_generalization_gap": 1.0,
                "representation_ceiling": 0.75,
                "buried_core_tail_risk": 0.55,
            },
            orthogonality_group="fold_diversity",
        ),
        DataTypeSpec(
            name="3_Paired_Cellular_aPCA_Plus_InVitro_dG",
            modality="paired_cross_assay_cellular",
            description=(
                "Matched-domain pairing of cellular abundance (aPCA/VAMP-seq) + in-vitro proteolysis ΔΔG "
                "on the SAME human domains (disentangles folding stability from cellular degrons/chaperones)."
            ),
            unit_label="paired_human_domains",
            unit_cost_usd=4_500.0,
            setup_cost_usd=10_000.0,
            cycle_days=28.0,
            current_coverage=4.0,     # Almost zero exact paired Domainome+MegaScale domains!
            half_saturation=10.0,
            snr_per_unit=1.20,
            max_units_per_wave=20,
            diagnostic_affinities={
                "cross_assay_transfer_gap": 1.0,
                "missing_3d_context": 0.65,
                "representation_ceiling": 0.40,
            },
            orthogonality_group="cellular_vs_invitro_gauge",
        ),
        DataTypeSpec(
            name="4_Orthogonal_Calorimetry_DSC_CD_Outliers",
            modality="orthogonal_calorimetry_tails",
            description=(
                "Low-to-medium-throughput biophysical calorimetry (DSC / nanoDSF / CD melt curves) "
                "strictly on high-epistemic-sigma buried-core catastrophic outliers (|e| > 2 kcal/mol; breaks "
                "proteolysis dynamic-range ceiling & kinetic-trapping artifacts)."
            ),
            unit_label="variant_panels_24mut",
            unit_cost_usd=4_000.0,
            setup_cost_usd=6_000.0,
            cycle_days=18.0,
            current_coverage=2.0,     # S669/FireProt-HF are tiny & literature-biased!
            half_saturation=8.0,
            snr_per_unit=1.45,
            max_units_per_wave=16,
            diagnostic_affinities={
                "buried_core_tail_risk": 1.0,
                "representation_ceiling": 0.70,
                "stabilizing_blindness": 0.50,
            },
            orthogonality_group="calorimetry_absolute_truth",
        ),
        DataTypeSpec(
            name="5_Mutant_Xtal_CryoEM_Rotamer_Solvent",
            modality="mutant_3d_structures_solvent",
            description=(
                "High-resolution (<1.8 Å) mutant crystal / Cryo-EM / room-temp multi-conformer structures "
                "on cavity-creating & buried-charge substitutions (directly resolves backbone relaxation & buried waters)."
            ),
            unit_label="mutant_structures",
            unit_cost_usd=6_000.0,
            setup_cost_usd=12_000.0,
            cycle_days=35.0,
            current_coverage=1.5,     # Fixed-backbone assumption is a top residual source!
            half_saturation=8.0,
            snr_per_unit=1.25,
            max_units_per_wave=12,
            diagnostic_affinities={
                "representation_ceiling": 0.90,
                "buried_core_tail_risk": 0.85,
                "missing_3d_context": 0.95,
            },
            orthogonality_group="structural_relaxation_water",
        ),
        DataTypeSpec(
            name="6_Stabilizing_Enriched_MultiMutant_Backgrounds",
            modality="stabilizing_enriched_screens",
            description=(
                "Wide DMS screens on partially destabilized mutant backgrounds (ΔG ≈ −1.5 kcal/mol), "
                "shifting the measurement channel to ~50/50 stabilizing vs. destabilizing (max Shannon entropy, F47!)."
            ),
            unit_label="sensitized_domain_screens",
            unit_cost_usd=2_800.0,
            setup_cost_usd=6_000.0,
            cycle_days=21.0,
            current_coverage=2.0,
            half_saturation=10.0,
            snr_per_unit=1.30,
            max_units_per_wave=24,
            diagnostic_affinities={
                "stabilizing_blindness": 1.0,
                "antisymmetry_gap": 0.70,
                "within_table_epistasis": 0.60,
            },
            orthogonality_group="thermodynamic_symmetry_epistasis",  # Shares symmetry group -> gets F31 discount if #1 active!
        ),
        DataTypeSpec(
            name="7_More_DeNovo_MiniProtein_Proteolysis",
            modality="denovo_miniprotein_dms",
            description=(
                "Additional de novo designed mini-protein cDNA proteolysis libraries (HEEH/HHH/Hall scaffolds — "
                "already heavily saturated in MegaScale & MGnify!)."
            ),
            unit_label="denovo_domains",
            unit_cost_usd=1_800.0,
            setup_cost_usd=3_000.0,
            cycle_days=14.0,
            current_coverage=180.0,   # Already heavily saturated -> low concave marginal return!
            half_saturation=25.0,
            snr_per_unit=0.90,
            max_units_per_wave=50,
            diagnostic_affinities={
                "representation_ceiling": 0.25,
                "within_table_epistasis": 0.25,
            },
            orthogonality_group="fold_diversity",
        ),
        DataTypeSpec(
            name="8_SequenceOnly_Global_AbsDG_No3D",
            modality="mgnify_seq_only_absdg",
            description=(
                "More single-point sequence-only global ΔG proteolysis scores without paired mutations or 3D structures "
                "(already proved weak finite-diff ΔΔG transfer: MAE 0.851, cat 11.5%)."
            ),
            unit_label="k_domain_batches",
            unit_cost_usd=2_000.0,
            setup_cost_usd=4_000.0,
            cycle_days=14.0,
            current_coverage=450.0,   # Massive 455k existing coverage in MGnify!
            half_saturation=40.0,
            snr_per_unit=0.35,
            max_units_per_wave=50,
            diagnostic_affinities={
                "scaffold_generalization_gap": 0.15,
            },
            orthogonality_group="global_abs_dg",
        ),
    ]


def main() -> None:
    head = ExperimentalDirectionHead(build_biophysics_data_catalogue(), same_group_redundancy_decay=0.65)

    # Real measured diagnostic profile A: Frontier Stack (ThermoStack_Grand + H-ASA + ESM3dG / Domainome audit)
    #   - Disj18 MAE = 0.499 (r^2 ~ 0.61 -> ~0.32 unexplained epistemic variance above ~0.07 assay noise)
    #   - r_BB low (~0.025 -> representation/modality ceiling!)
    #   - Buried-core cat rate ~3.5%, overall cat rate ~1.45%
    #   - Stabilizing sign inversion still 44% on ThermoStack_Grand (0.44 - 0.15 excess ~ 0.30)
    #   - Scaffold gap strong in PLMs (+0.11 kcal/mol), cross-assay Domainome gap substantial (~0.55)
    #   - Missing mutant 3D relaxation/water structures (~0.75)
    diag_frontier = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=0.34,
        adversary_rbb_r2=0.025,
        catastrophic_error_rate=0.0145,
        buried_core_cat_rate=0.035,
        antisymmetry_violation=0.25,       # ThermoStack has 0 fixed-backbone antisym, but real backbone relaxation breaks it on Ssym!
        positive_effect_blindness=0.35,    # 44% stabilizing sign inversion still unresolved!
        scaffold_familiarity_gap=0.11,     # Natural - De Novo gap on PLM pillars
        cross_assay_gap=0.55,              # MegaScale -> Domainome cellular abundance transfer gap
        missing_3d_structure_frac=0.75,    # Missing mutant 3D relaxed structures + Domainome 3D PDB integration
    )

    # Real measured diagnostic profile B: Compact 40p SAN Crystal Stack (0.616 MAE, 3 Overfit Detector flags)
    diag_san40 = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=0.52,
        adversary_rbb_r2=0.0305,
        catastrophic_error_rate=0.0273,
        buried_core_cat_rate=0.042,
        antisymmetry_violation=0.90,       # Flagged: -1.466 kcal/mol antisymmetry bias!
        positive_effect_blindness=0.80,    # Flagged: 89.9% stabilizing sign inversion!
        scaffold_familiarity_gap=0.01,
        cross_assay_gap=0.65,
        missing_3d_structure_frac=0.80,
    )

    out = {}
    for label, diag in (("frontier_thermostack_hasa", diag_frontier), ("compact_san40p_crystal", diag_san40)):
        ranked = head.rank_data_types(diag)
        p_uncon = head.plan_unconstrained(diag)
        p_50k = head.plan_with_budget(diag, 50_000.0)
        p_150k = head.plan_with_budget(diag, 150_000.0)
        p_500k = head.plan_with_budget(diag, 500_000.0)
        out[label] = {
            "signals": diag.signal_vector(),
            "marginal_utility_ranking": [r.to_dict() for r in ranked],
            "unconstrained_wide_plan": p_uncon.to_dict(),
            "budget_50k_plan": p_50k.to_dict(),
            "budget_150k_plan": p_150k.to_dict(),
            "budget_500k_plan": p_500k.to_dict(),
        }

    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print crisp human-readable summary for the Frontier Stack
    f = out["frontier_thermostack_hasa"]
    print("=== FRONTIER STACK (ThermoStack + H-ASA) MARGINAL UTILITY BY DATA TYPE ===", flush=True)
    for rank_i, r in enumerate(f["marginal_utility_ranking"], 1):
        print(
            f"  #{rank_i} {r['name']:44s} | MU/$10k={r['marginal_utility_per_10k_usd']:.4f}b "
            f"| 1st-unit EIG={r['marginal_eig_first_unit']:.4f}b | rel={r['diagnostic_relevance']:.2f} "
            f"| drivers={r['dominant_drivers']}",
            flush=True,
        )
    for pname in ("unconstrained_wide_plan", "budget_50k_plan", "budget_150k_plan", "budget_500k_plan"):
        p = f[pname]
        print(
            f"\n--- {pname.upper()} (${p['total_cost_usd']:,.0f}, {p['n_distinct_modalities']} modalities, "
            f"{p['estimated_wall_days']:.0f}d, EIG={p['total_expected_eig_bits']:.2f}b vs Wedge={p['popper_wedge_baseline_eig_bits']:.2f}b "
            f"[{p['wide_over_wedge_ratio']:.2f}x]) ---",
            flush=True,
        )
        for a in p["allocations"]:
            print(
                f"    Wave {a['wave']} | {a['name']:44s} | {a['units']:2d} {a['unit_label']:24s} "
                f"| ${a['total_cost_usd']:9,.0f} | EIG={a['expected_eig_bits']:.3f}b",
                flush=True,
            )
    print(f"\nSaved -> {RESULTS_OUT}", flush=True)


if __name__ == "__main__":
    main()
