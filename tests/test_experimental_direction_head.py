"""Unit tests for `san.hasa.ExperimentalDirectionHead` (marginal data-type utility & wide > wedge)."""
from __future__ import annotations

import numpy as np

from san.hasa import (
    AdaptiveExplorationController,
    DataTypeSpec,
    ExperimentalDirectionHead,
    HASAOrchestrator,
    HASA_CHANGELOG,
    HASA_VERSION,
    LATENT_FAILURE_AXES,
    MissionSpec,
    ModelDiagnosticsForExperiment,
    SymbolicASAWorker,
    diagnose_prior_uncertainty_tradeoff,
    estimate_empirical_projection,
    estimate_empirical_projection_detailed,
    hasa_version_banner,
    rank_horizon_opportunities,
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


def test_oblique_current_data_emits_contrast_eigenvector_and_rejects_collinear_repeat() -> None:
    """When current training data is oblique (e.g., A + B confounded), Σ_cur has a contrast eigenvector (A − B).
    The head must emit BOTH the signed target vector and deconfounding advice, reject collinear repeats
    (even when diagonal uncertainty still looks ~50%!), and pick angle-breaking proxies."""
    # Current oblique training dataset measures (antisymmetry_gap + stabilizing_blindness) along (+0.707, +0.707)
    current_oblique = [
        DataTypeSpec(
            name="CURRENT_Oblique_Train_A_Plus_B",
            modality="oblique_baseline",
            acquisition_kind="load_existing_dataset",
            description="Already-observed oblique assay measuring A + B together",
            unit_label="assays",
            unit_cost_usd=0.0,
            half_saturation=5.0,
            snr_per_unit=1.0,
            available_existing_units=200,
            diagnostic_affinities={"antisymmetry_gap": 0.7071, "stabilizing_blindness": 0.7071},
        )
    ]
    candidates = [
        # TRAP: Collinear repeat along exact same (+0.707, +0.707) angle — cheap, high naive diagonal score, ZERO real info!
        DataTypeSpec(
            name="TRAP_Collinear_Repeat_A_Plus_B",
            modality="collinear_repeat",
            acquisition_kind="wet_lab_experiment",
            description="Collinear repeat of already-observed A + B assay",
            unit_label="panels",
            unit_cost_usd=1_000.0,
            setup_cost_usd=1_000.0,
            half_saturation=5.0,
            snr_per_unit=1.2,
            diagnostic_affinities={"antisymmetry_gap": 0.7071, "stabilizing_blindness": 0.7071},
        ),
        # ANGLE-BREAKER 1: Differently-angled oblique proxy (+0.85, -0.35) — breaks the confound cleanly!
        DataTypeSpec(
            name="WIN_AngleBreaking_Oblique_Proxy",
            modality="angle_breaker",
            acquisition_kind="wet_lab_experiment",
            description="Cheap differently-angled oblique proxy breaking A + B degeneracy",
            unit_label="panels",
            unit_cost_usd=2_000.0,
            setup_cost_usd=2_000.0,
            half_saturation=8.0,
            snr_per_unit=1.0,
            diagnostic_affinities={"antisymmetry_gap": 0.85, "stabilizing_blindness": -0.35},
        ),
        # ANGLE-BREAKER 2: Pure single-axis anchor (1.0, 0.0) — also breaks A + B confound at sin²(45°) = 0.5!
        DataTypeSpec(
            name="ALT_Single_Axis_Anchor_A",
            modality="single_axis_anchor",
            acquisition_kind="wet_lab_experiment",
            description="Single-axis anchor on A alone",
            unit_label="panels",
            unit_cost_usd=3_500.0,
            setup_cost_usd=4_000.0,
            half_saturation=8.0,
            snr_per_unit=1.0,
            diagnostic_affinities={"antisymmetry_gap": 1.0},
        ),
    ]
    diag = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=0.0,
        adversary_rbb_r2=0.0,
        catastrophic_error_rate=0.0,
        antisymmetry_violation=0.90,
        positive_effect_blindness=0.90,
    )
    head = ExperimentalDirectionHead(candidates, current_data_sources=current_oblique)
    ranked = head.rank_data_types(diag)
    plan = head.plan_with_budget(diag, budget_usd=30_000.0)

    # 1. Diagonal uncertainties are STILL ~50% of prior on BOTH axes (proving diagonal-only would be fooled!)
    assert plan.residual_axis_uncertainty_before["antisymmetry_gap"] > 0.40
    assert plan.residual_axis_uncertainty_before["stabilizing_blindness"] > 0.40

    # 2. Top spectral target direction MUST recover the exact contrast confound (+0.707, -0.707) + advice!
    assert len(plan.target_directions_before_plan) >= 1
    top_dir = plan.target_directions_before_plan[0]
    assert top_dir.confound_kind == "contrast_confound"
    assert top_dir.is_oblique_confound is True
    v_a = top_dir.target_vector["antisymmetry_gap"]
    v_b = top_dir.target_vector["stabilizing_blindness"]
    assert v_a * v_b < -0.45  # Opposing signs (~+0.707 and -0.707)!
    assert "Do NOT repeat collinear" in top_dir.advice

    # 3. Collinear trap MUST have tiny angle_break_efficiency (<5%), trigger a warning, and get $0 allocation!
    trap = next(r for r in ranked if r.name == "TRAP_Collinear_Repeat_A_Plus_B")
    breaker = next(r for r in ranked if r.name == "WIN_AngleBreaking_Oblique_Proxy")
    anchor = next(r for r in ranked if r.name == "ALT_Single_Axis_Anchor_A")
    assert trap.angle_break_efficiency < 0.05
    assert breaker.angle_break_efficiency > 0.70
    assert anchor.angle_break_efficiency > 0.45
    assert ranked[0].name == "WIN_AngleBreaking_Oblique_Proxy"
    assert any("TRAP_Collinear_Repeat_A_Plus_B" in w_msg for w_msg in plan.avoid_collinear_warnings)
    assert all(a.name != "TRAP_Collinear_Repeat_A_Plus_B" for a in plan.allocations)


def test_empirical_projection_estimation_from_residuals() -> None:
    """Verify cross-fitted `estimate_empirical_projection` recovers signed oblique loadings AND defeats p >= n null overfit."""
    rng = np.random.default_rng(7)
    n = 400
    # 8 zero-mean orthonormal residual axes
    X = rng.normal(size=(n, 8))
    X -= X.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(X)
    Q -= Q.mean(axis=0, keepdims=True)
    Q /= np.linalg.norm(Q, axis=0, keepdims=True)
    # Candidate oblique signal = 0.8 * axis_2 (antisymmetry) - 0.6 * axis_3 (stabilizing)
    c = 0.8 * Q[:, 2] - 0.6 * Q[:, 3]
    est = estimate_empirical_projection(c, Q)
    assert abs(est["antisymmetry_gap"] - 0.8) < 0.01
    assert abs(est["stabilizing_blindness"] - (-0.6)) < 0.01
    assert abs(est["missing_3d_context"]) < 0.01

    # High-dimensional null control (n=64, p=80): must NOT overfit to ~1.0!
    null_r2s = []
    for seed in range(93001, 93011):
        r = np.random.default_rng(seed)
        x_null = r.normal(size=(64, 80))
        y_null = r.normal(size=64)
        rep = estimate_empirical_projection_detailed(x_null, y_null[:, None], axes=("target",), seed=seed)
        null_r2s.append(rep.shrunk_loadings["target"] ** 2)
    assert float(np.mean(null_r2s)) < 0.02


def test_independent_review_finite_counterexamples_and_goal_oriented_contrast() -> None:
    """Verify all counterexamples from direction_review/audit.py:
    exact 0.5-bit real Gaussian scale, narrow_wins, load_first, fair cap tie, zero_cost,
    and Attia et al. Thm 3.3 goal-oriented contrast target T = [1, -1]."""
    diag = ModelDiagnosticsForExperiment(1.0, 0.0, 0.0, cross_assay_gap=1.0)
    ax0, ax5 = LATENT_FAILURE_AXES[0], LATENT_FAILURE_AXES[5]

    def mk(name: str, cost: float, prec: float, vec: tuple[float, float], existing: bool = False, cap: int = 1) -> DataTypeSpec:
        return DataTypeSpec(
            name=name, modality=name, description="syn", unit_label="u",
            unit_cost_usd=cost, snr_per_unit=prec, half_saturation=1.0, current_coverage=0.0,
            max_units_per_wave=cap,
            diagnostic_affinities={ax0: vec[0], ax5: vec[1]},
            acquisition_kind="load_existing_dataset" if existing else "wet_lab_experiment",
            available_existing_units=cap if existing else None,
        )

    # 1. Exact real-Gaussian 0.5-bit scale
    p_unit = ExperimentalDirectionHead([mk("A", 1, 1, (1, 0))]).plan_with_budget(diag, 1.0)
    assert abs(p_unit.total_expected_eig_bits - 0.5) < 1e-12

    # 2. Fair cap tie: single source with cap=1 under budget=4 must tie narrow baseline (ratio == 1.0)
    p_cap = ExperimentalDirectionHead([mk("A", 1, 1, (1, 0), cap=1)]).plan_with_budget(diag, 4.0)
    assert abs(p_cap.wide_over_wedge_ratio - 1.0) < 1e-12

    # 3. Zero-cost source must be selected even at budget_usd == 0.0
    p_zero = ExperimentalDirectionHead([mk("free", 0, 1, (1, 0), existing=True)]).plan_with_budget(diag, 0.0)
    assert len(p_zero.allocations) == 1 and abs(p_zero.total_expected_eig_bits - 0.5) < 1e-12

    # 4. Narrow_wins: exact solver selects B=[0, 1, 0] instead of suboptimal [1, 0, 1]
    p_narrow = ExperimentalDirectionHead([
        mk("A", 1, 1.0, (1, 0)), mk("B", 2, 2.9, (1, 0)), mk("C", 1, 0.6, (0, 1))
    ]).plan_with_budget(diag, 2.0)
    assert [a.name for a in p_narrow.allocations] == ["B"]

    # 5. Load-first fairness: expensive low-value existing source must NOT beat higher-value wet source
    p_load = ExperimentalDirectionHead([
        mk("old", 2, 0.1, (1, 0), existing=True), mk("new", 2, 3.0, (1, 0))
    ]).plan_with_budget(diag, 2.0)
    assert [a.name for a in p_load.allocations] == ["new"]

    # 6. Goal-oriented contrast target T = e_0 - e_5: must pick `first` (drops target var 2.0 -> 1.5), NOT `sum`!
    T = np.zeros(len(LATENT_FAILURE_AXES), dtype=np.float64)
    T[0] = 1.0
    T[5] = -1.0
    pair = [mk("sum", 1, 1.0, (1, 1)), mk("first", 1, 1.0, (1, 0))]
    p_goal = ExperimentalDirectionHead(pair, target_operator=T, objective_mode="goal_d_opt").plan_with_budget(diag, 1.0)
    assert [a.name for a in p_goal.allocations] == ["first"]
    assert p_goal.target_variance_before is not None and abs(p_goal.target_variance_before - 2.0) < 1e-9
    assert p_goal.target_variance_after is not None and abs(p_goal.target_variance_after - 1.5) < 1e-9


def test_adaptive_controller_recovers_complementary_pair_and_rejects_shift_decoy() -> None:
    """Verify AdaptiveExplorationController recovers a zero-marginal complementary pair (c, z) via
    probe+reconsideration while rejecting high-dim null and group-shift misleading decoys."""
    rng = np.random.default_rng(123)
    n_fit, n_conf = 180, 120
    n_tot = n_fit + n_conf
    x0 = rng.normal(size=(n_tot, 1))
    c = rng.choice([-1.0, 1.0], size=(n_tot, 1))
    z = rng.normal(size=(n_tot, 1))
    y = 2.0 * (c[:, 0] * z[:, 0]) + 0.5 * x0[:, 0] + 0.25 * rng.normal(size=n_tot)

    # Misleading shift decoy: tracks y on fit split, flips sign on independent confirm split!
    decoy_shift = np.zeros((n_tot, 1))
    decoy_shift[:n_fit, 0] = 0.85 * y[:n_fit] + 0.3 * rng.normal(size=n_fit)
    decoy_shift[n_fit:, 0] = -0.85 * y[n_fit:] + 0.3 * rng.normal(size=n_conf)
    decoy_null60 = rng.normal(size=(n_tot, 60))

    sources = {
        "cal_flag_c": c,
        "sensor_z": z,
        "misleading_shift": decoy_shift,
        "null_p60": decoy_null60,
    }
    specs = [
        {"name": "cal_flag_c", "probe_cost": 0.3, "full_cost": 2.0},
        {"name": "sensor_z", "probe_cost": 0.3, "full_cost": 2.0},
        {"name": "misleading_shift", "probe_cost": 0.3, "full_cost": 1.5},
        {"name": "null_p60", "probe_cost": 0.3, "full_cost": 1.5},
    ]
    ctrl = AdaptiveExplorationController(seed=11)
    trace = ctrl.run_episode(
        X_base_fit=x0[:n_fit],
        y_fit=y[:n_fit],
        groups_fit=np.arange(n_fit) // 10,
        X_base_confirm=x0[n_fit:],
        y_confirm=y[n_fit:],
        source_specs=specs,
        budget=8.0,
        probe_reveal_fn=lambda nm: sources[nm][:n_fit],
        full_reveal_fn=lambda nm: (sources[nm][:n_fit], sources[nm][n_fit:]),
        allow_interactions=True,
    )
    assert "cal_flag_c" in trace.accepted_sources and "sensor_z" in trace.accepted_sources
    assert "misleading_shift" not in trace.accepted_sources
    assert "null_p60" not in trace.accepted_sources
    assert trace.final_val_loss < 0.25 * trace.baseline_val_loss


def test_prior_vs_uncertainty_tradeoff_geometry_and_weitzman_horizon_phase_transition() -> None:
    """Verify HorizonExplorationTheory.lean Thms 4-9 numerically:
      1. Off-Pareto gradients admit a strict simultaneous-improvement direction (γ > 0).
      2. On-Pareto antiparallel gradients certify a genuine irreducible tradeoff (γ = 0).
      3. Sequential reversible Weitzman ordering probes rare high-impact FIRST even with LOWER
         standalone EV, while single-shot budgets and strong-prior reversals flip cleanly!"""
    # 1. Off-Pareto: prior gradient [2, 1], uncertainty gradient [0, 3] -> γ > 0, simultaneous win!
    rep_off = diagnose_prior_uncertainty_tradeoff([2.0, 1.0], [0.0, 3.0])
    assert rep_off.has_simultaneous_improvement is True
    assert rep_off.is_genuine_pareto_tradeoff is False
    assert rep_off.common_improvement_margin_gamma > 1.0
    assert rep_off.prior_directional_derivative >= rep_off.common_improvement_margin_gamma - 1e-9
    assert rep_off.uncertainty_directional_derivative >= rep_off.common_improvement_margin_gamma - 1e-9

    # 2. On-Pareto: antiparallel gradients [3, -6] and [-1, 2] -> γ = 0, genuine tradeoff slope = 3.0!
    rep_on = diagnose_prior_uncertainty_tradeoff([3.0, -6.0], [-1.0, 2.0])
    assert rep_on.has_simultaneous_improvement is False
    assert rep_on.is_genuine_pareto_tradeoff is True
    assert rep_on.common_improvement_margin_gamma == 0.0
    assert rep_on.pareto_tradeoff_slope is not None and abs(rep_on.pareto_tradeoff_slope - 3.0) < 1e-9

    # 3. Weitzman Theorem 8 witness: Rare High-Impact has LOWER standalone EV (4 < 7) yet HIGHER index (90 > 8.75)!
    safe = DataTypeSpec(
        name="Safe_Prior_Incremental", modality="safe", description="High-prob incremental",
        unit_label="probe", unit_cost_usd=1.0, probe_cost_usd=1.0,
        hit_probability=0.80, upside_importance=10.0, horizon_barrier_bits=0.0,
    )
    rare = DataTypeSpec(
        name="Rare_OverHorizon_Jump", modality="horizon", description="Low-prob transformative jump",
        unit_label="probe", unit_cost_usd=1.0, probe_cost_usd=1.0,
        hit_probability=0.05, upside_importance=100.0, horizon_barrier_bits=18.0,
    )

    # Sequential reversible budget (can afford both -> Pandora's Box): Rare goes FIRST!
    seq_rank = rank_horizon_opportunities([safe, rare], budget_usd=5.0, sequential_reversible=True)
    assert seq_rank[0].name == "Rare_OverHorizon_Jump"
    assert seq_rank[0].selection_regime == "sequential_weitzman_index"
    assert seq_rank[0].standalone_expected_net_value < seq_rank[1].standalone_expected_net_value
    assert seq_rank[0].weitzman_reservation_index > seq_rank[1].weitzman_reservation_index
    assert seq_rank[0].warp_lambda_to_flatten is not None and 0.0 < seq_rank[0].warp_lambda_to_flatten < 1.0
    assert seq_rank[0].requires_unwarped_independent_gate is True

    # Single-shot tight budget (fits only 1 probe -> no backup): flips cleanly to Safe_Prior_Incremental!
    one_rank = rank_horizon_opportunities([safe, rare], budget_usd=1.5, sequential_reversible=True)
    assert one_rank[0].name == "Safe_Prior_Incremental"
    assert one_rank[0].selection_regime == "single_shot_expected_value"

    # Strong-prior reversal (Theorem 9 phase boundary): safe z1 = 20 - 1/0.8 = 18.75 > rare z2 = 60 - 0.5/0.01 = 10.0
    strong_safe = DataTypeSpec(
        name="Strong_Prior", modality="safe", description="Strong prior",
        unit_label="probe", unit_cost_usd=1.0, probe_cost_usd=1.0,
        hit_probability=0.80, upside_importance=20.0,
    )
    weak_longshot = DataTypeSpec(
        name="Weak_Longshot", modality="horizon", description="Too unlikely for cost",
        unit_label="probe", unit_cost_usd=0.5, probe_cost_usd=0.5,
        hit_probability=0.01, upside_importance=60.0,
    )
    rev_rank = rank_horizon_opportunities([strong_safe, weak_longshot], budget_usd=5.0, sequential_reversible=True)
    assert rev_rank[0].name == "Strong_Prior"

    # Monte Carlo empirical check of Theorem 8 (20,000 paired draws): EV(Rare->Safe) - EV(Safe->Rare) == p2 * c1 = +0.05!
    rng = np.random.default_rng(42)
    n_mc = 20_000
    hit_safe = rng.random(n_mc) < 0.80
    hit_rare = rng.random(n_mc) < 0.05
    # Order Rare -> Safe: pay 1.0 for rare; if miss, pay 1.0 for safe; keep max payoff
    pay_rs = np.where(hit_rare, 100.0 - 1.0, np.where(hit_safe, 10.0 - 2.0, -2.0))
    # Order Safe -> Rare: pay 1.0 for safe; since z_rare=90 > V_safe=10, always still probe rare (pay +1.0); keep max
    pay_sr = np.where(hit_rare, 100.0 - 2.0, np.where(hit_safe, 10.0 - 2.0, -2.0))
    diff = float(np.mean(pay_rs - pay_sr))
    assert abs(diff - 0.05) < 0.006

    # Verify H-ASA semantic version metadata is exposed and stamped into plan dicts
    assert HASA_VERSION == "1.0.0-rc1"
    assert HASA_VERSION in HASA_CHANGELOG
    banner = hasa_version_banner()
    assert banner["hasa_version"] == HASA_VERSION
    # Verify Tier-0 GIGO guards are standard defaults on MissionSpec
    m_def = MissionSpec(mission_name="default_gigo_check", objective="check defaults")
    assert m_def.eki_resistance_bits == 2.0
    assert m_def.maintain_prior_independent_shadow is True
    assert m_def.enable_active_doubt is True


def test_hasa_orchestrator_runs_with_future_direction_head_enabled() -> None:
    """Verify HASAOrchestrator(..., future_direction_head=...) attaches live Future Directions plans to HASARunReport."""
    from san.hasa import ExternalEKIPillar, ParallelEKIScoutWorker

    rng = np.random.default_rng(77)
    n_tr, n_sc, n_cf = 120, 60, 60
    X = rng.normal(size=(n_tr + n_sc + n_cf, 4))
    y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * rng.normal(size=n_tr + n_sc + n_cf)
    mission = MissionSpec(
        mission_name="future_head_smoke",
        objective="predict y with live future direction head",
        max_cycles=2,
        max_overfit_flags=None,
    )
    pillar = ExternalEKIPillar(
        name="LinearPillar",
        predictor_fn=lambda X_in: 1.4 * X_in[:, 0] - 0.7 * X_in[:, 1],
    )
    head = ExperimentalDirectionHead(_sample_catalogue())
    orch = HASAOrchestrator(
        mission,
        X_train=X[:n_tr], y_train=y[:n_tr],
        X_screen=X[n_tr:n_tr + n_sc], y_screen=y[n_tr:n_tr + n_sc],
        X_confirm=X[n_tr + n_sc:], y_confirm=y[n_tr + n_sc:],
        parallel_eki_worker=ParallelEKIScoutWorker([pillar]),
        future_direction_head=head,
        future_budget_usd=100_000.0,
        future_extra_diagnostics={"missing_3d_structure_frac": 0.65, "cross_assay_gap": 0.45},
    )
    rep = orch.run()
    assert rep.hasa_version == HASA_VERSION
    assert rep.future_directions is not None
    assert len(rep.future_directions["ranked_data_types"]) == len(_sample_catalogue())
    assert rep.future_directions["unconstrained_plan"]["total_expected_eig_bits"] > 0.0
    assert rep.future_directions["budgeted_plan"]["total_cost_usd"] <= 100_000.0 + 1e-6


def test_gigo_epistemic_resistance_and_active_doubt_block_iid_correlated_false_theorem() -> None:
    """GIGO stress test: a plausible IID-correlated false theorem improves global confirm MSE by
    fitting majority groups while poisoning a minority subgroup (+80% MAE). Active Doubt +
    Prior-Independent Shadow must reject it; Epistemic Resistance must penalize `assumed` EKI."""
    from san.hasa import PillarProposal, Tier0Gatekeeper

    rng = np.random.default_rng(314)
    n = 100
    groups = np.array([0] * 40 + [1] * 40 + [2] * 20)
    y = rng.normal(scale=2.0, size=n)

    # First-principles shadow: uniform moderate error across ALL 3 groups (~0.60 MAE)
    pred_fp = y + rng.normal(scale=0.70, size=n)
    # Plausible IID-correlated false theorem: tiny error on groups 0 & 1 (80% of data!),
    # so global MSE is MUCH lower than pred_fp — yet it poisons minority group 2 (+100% worse MAE)!
    pred_false_thm = y.copy()
    pred_false_thm[groups != 2] += rng.normal(scale=0.15, size=80)
    pred_false_thm[groups == 2] += 1.45  # Severe systematic bias on minority subgroup 2!

    fp_prop = PillarProposal(
        name="FirstPrinciples_Crystal", role="2A_symbolic_asa",
        pred_screen=pred_fp, pred_confirm=pred_fp, struct_bits=6.0,
    )
    false_eki_prop = PillarProposal(
        name="FalseTheorem_IID_Shortcut", role="2B_parallel_eki_scout",
        pred_screen=pred_false_thm, pred_confirm=pred_false_thm, struct_bits=8.0,
        provenance={"evidence_level": "assumed"},
    )

    # With GIGO guards ON: Active Doubt catches minority group 2 poisoning and blocks the false theorem!
    mission_guarded = MissionSpec(
        mission_name="gigo_subgroup_test",
        objective="block IID shortcut poisoning minority subgroup",
        max_overfit_flags=None,
        eki_resistance_bits=12.0,
        maintain_prior_independent_shadow=True,
        enable_active_doubt=True,
        max_worst_group_regret_vs_shadow=0.15,
    )
    gk = Tier0Gatekeeper(mission_guarded, y, groups_confirm=groups)
    ev_fp = gk.evaluate_and_gate(fp_prop, cycle_idx=0)
    assert ev_fp.accepted is True
    assert gk.prior_independent_shadow_proposal is fp_prop

    ev_bad = gk.evaluate_and_gate(false_eki_prop, cycle_idx=1)
    assert ev_bad.accepted is False
    assert any("active_doubt_subgroup_veto" in r for r in ev_bad.rejection_reasons)
    assert gk.champion_proposal is fp_prop
    assert len(gk.active_doubt_events) == 1

    # Epistemic resistance surcharge test: weak gain rejected when `assumed`, accepted when `experimentally_demonstrated`!
    pred_modest = y + 0.85 * (pred_fp - y)
    weak_assumed = PillarProposal(
        name="Modest_Assumed_EKI", role="2B_parallel_eki_scout",
        pred_screen=pred_modest, pred_confirm=pred_modest, struct_bits=6.0,
        provenance={"evidence_level": "assumed"},
    )
    weak_demo = PillarProposal(
        name="Modest_Demonstrated_EKI", role="2B_parallel_eki_scout",
        pred_screen=pred_modest, pred_confirm=pred_modest, struct_bits=6.0,
        provenance={"evidence_level": "experimentally_demonstrated"},
    )
    mission_res = MissionSpec(
        mission_name="gigo_resistance_test", objective="test resistance surcharge",
        max_overfit_flags=None, eki_resistance_bits=30.0,
    )
    gk_r1 = Tier0Gatekeeper(mission_res, y, groups_confirm=groups)
    gk_r1.evaluate_and_gate(fp_prop, cycle_idx=0)
    ev_ass = gk_r1.evaluate_and_gate(weak_assumed, cycle_idx=1)
    assert ev_ass.accepted is False
    assert ev_ass.provenance.get("eki_resistance_tax_bits", 0.0) == 30.0

    gk_r2 = Tier0Gatekeeper(mission_res, y, groups_confirm=groups)
    gk_r2.evaluate_and_gate(fp_prop, cycle_idx=0)
    ev_dem = gk_r2.evaluate_and_gate(weak_demo, cycle_idx=1)
    assert ev_dem.accepted is True
    assert ev_dem.provenance.get("eki_resistance_tax_bits", 0.0) == 0.0


def test_gigo_active_doubt_evicts_anchored_eki_when_first_principles_catches_up() -> None:
    """GIGO anchoring test: an early EKI pillar accepted before first-principles converges must be
    evicted by Active Doubt once a clean prior-independent shadow matches/closes the gap."""
    from san.hasa import PillarProposal, Tier0Gatekeeper

    rng = np.random.default_rng(99)
    n = 100
    y = rng.normal(scale=2.0, size=n)
    # Early EKI accepted first (moderate error 0.50, high struct_bits=18, assumed resistance=10)
    pred_eki = y + rng.normal(scale=0.50, size=n)
    # Later first-principles Crystal catches up (error 0.51, compact struct_bits=4)
    pred_fp = y + rng.normal(scale=0.51, size=n)

    mission = MissionSpec(
        mission_name="gigo_eviction_test", objective="evict anchored EKI",
        max_overfit_flags=None, eki_resistance_bits=10.0,
        maintain_prior_independent_shadow=True, enable_active_doubt=True,
    )
    gk = Tier0Gatekeeper(mission, y)
    ev1 = gk.evaluate_and_gate(
        PillarProposal("Early_Anchored_EKI", "2B_parallel_eki_scout", pred_eki, pred_eki, struct_bits=18.0, provenance={"evidence_level": "assumed"}),
        cycle_idx=0,
    )
    assert ev1.accepted is True
    assert gk.champion_proposal is not None and gk.champion_proposal.name == "Early_Anchored_EKI"

    # First-principles shadow arrives (even if rejected by raw MSE vs EKI, it updates the shadow!)
    gk.evaluate_and_gate(
        PillarProposal("FirstPrinciples_CaughtUp", "2A_symbolic_asa", pred_fp, pred_fp, struct_bits=4.0),
        cycle_idx=1,
    )
    evict = gk.run_active_doubt_eviction(cycle_idx=1)
    assert evict is not None
    assert evict["evicted_proposal"] == "Early_Anchored_EKI"
    assert gk.champion_proposal is not None and gk.champion_proposal.name == "FirstPrinciples_CaughtUp"


def test_gigo_direction_head_assumed_prior_resistance_and_trust_decay() -> None:
    """Verify ExperimentalDirectionHead discounts `assumed` sources under `assumed_prior_resistance`
    and decays trust automatically when realized empirical gain contradicts an assumed forecast."""
    s_assumed = DataTypeSpec(
        name="Assumed_Unverified_Theorem", modality="assumed", description="Unverified prior",
        unit_label="u", unit_cost_usd=100.0, half_saturation=10.0, snr_per_unit=1.2,
        diagnostic_affinities={"antisymmetry_gap": 1.0}, evidence_level="assumed",
    )
    s_demo = DataTypeSpec(
        name="Demonstrated_Empirical_Data", modality="demo", description="Verified data",
        unit_label="u", unit_cost_usd=100.0, half_saturation=10.0, snr_per_unit=1.0,
        diagnostic_affinities={"antisymmetry_gap": 1.0}, evidence_level="experimentally_demonstrated",
    )
    diag = ModelDiagnosticsForExperiment(0.2, 0.0, 0.0, antisymmetry_violation=0.9)

    # Without resistance: higher-SNR assumed source ranks #1
    h0 = ExperimentalDirectionHead([s_assumed, s_demo], assumed_prior_resistance=0.0)
    assert h0.rank_data_types(diag)[0].name == "Assumed_Unverified_Theorem"

    # With assumed_prior_resistance=0.6: experimentally demonstrated source ranks #1!
    h_res = ExperimentalDirectionHead([s_assumed, s_demo], assumed_prior_resistance=0.6)
    assert h_res.rank_data_types(diag)[0].name == "Demonstrated_Empirical_Data"

    # Empirical trust decay on a falsified forecast (predicted 1.0, realized 0.0)
    t1 = h0.update_source_trust("Assumed_Unverified_Theorem", predicted_gain=1.0, realized_gain=0.0)
    t2 = h0.update_source_trust("Assumed_Unverified_Theorem", predicted_gain=1.0, realized_gain=0.0)
    assert t2 < t1 < 0.6
    assert h0.rank_data_types(diag)[0].name == "Demonstrated_Empirical_Data"

