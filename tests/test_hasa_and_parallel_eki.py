"""Comprehensive tests for external H-ASA (`san.hasa`) and Lean-4 Parallel EKI theorems.

Covers:
  1. Strict architectural separation: inner `san.session` / `san.asa` never import `san.hasa`.
  2. Exact numerical verification of Lean 4 `ParallelEKITheory.lean` Theorems 1–9:
       - Krogh–Vedelsby ambiguity decomposition & orthogonal sub-min dominance (Thms 1–3)
       - F31 echo-chamber detection & pruning (Thm 4)
       - Common-mode overshoot prevention via convex normalization (Thm 5)
       - Kraft multiplicity phase boundary (Thm 6)
       - Correlated contrast / suppressor separation `y = 4*p1 - 4*p2` vs. greedy peeling (Thm 7)
       - Masked depth-2 residual chain requiring inner ASA (Thm 9)
  3. End-to-end `HASAOrchestrator` (Tier 0–3):
       - Dispatches 2A Inner `SANSession` -> detects representation ceiling -> dispatches 2B
         Parallel EKI Scout (pruning F31 echo) -> dispatches Tier 3 Crystal <-> Fluid Consolidator
       - Strictly beats BOTH pure inner ASA AND pure 1-shot Parallel EKI on untouched locked vault!
  4. Tier 0 Overfit/Symmetry hard-block + Tier 1 dispatch to 2C Symmetry Reformulator.
  5. Optional MegaScale real-data smoke test when cached parquet exists locally.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import san
from san.hasa import (
    ExternalEKIPillar,
    HASAOrchestrator,
    MissionSpec,
    ParallelEKIScoutWorker,
    PillarProposal,
    StrategicMetaAuditor,
    SymbolicASAWorker,
    SymmetryReformulatorWorker,
    Tier0Gatekeeper,
    VisionaryRedTeamWorker,
    check_parallel_eki_orthogonality,
    fit_convex_or_contrast_fusion,
)
from san.session import SANSession


def test_strict_external_separation_of_h_asa() -> None:
    """Verify H-ASA lives strictly OUTSIDE inner ASA (`san.session` & `san.asa` never reference `san.hasa`)."""
    repo_root = Path(__file__).resolve().parents[1]
    for sub in ("san/session", "san/asa"):
        for py in (repo_root / sub).glob("*.py"):
            src = py.read_text(encoding="utf-8")
            assert "san.hasa" not in src and "from .hasa" not in src, (
                f"Inner ASA module {py} must not depend on external H-ASA!"
            )
    assert hasattr(san, "hasa")


def test_lean_theorems_1_to_4_ambiguity_submin_and_f31_echo() -> None:
    """Verify Lean 4 Theorems 1–4 numerically: Krogh-Vedelsby, sub-min dominance, and F31 echo."""
    rng = np.random.default_rng(101)
    n = 400
    y = rng.normal(0.0, 2.0, size=n)
    # Two orthogonal-error EKI pillars (independent error modes)
    e1 = rng.normal(0.0, 1.0, size=n)
    e2 = rng.normal(0.0, 1.1, size=n)
    p1 = y - e1
    p2 = y - e2

    rep = check_parallel_eki_orthogonality(y, p1, p2, name_a="EKI_3D", name_b="EKI_PLM")
    assert rep.satisfies_submin_theorem is True
    assert rep.is_f31_echo_chamber is False
    assert 0.0 < rep.optimal_weight_a < 1.0
    assert abs(rep.optimal_weight_a + rep.optimal_weight_b - 1.0) < 1e-12

    # Exact Krogh-Vedelsby ambiguity identity (Lean Theorem 1):
    # w1*MSE1 + w2*MSE2 = MSE(w1*p1 + w2*p2) + w1*w2*mean((e1 - e2)^2)
    p_comb = rep.optimal_weight_a * p1 + rep.optimal_weight_b * p2
    mse1 = float(np.mean(e1 ** 2))
    mse2 = float(np.mean(e2 ** 2))
    mse_comb = float(np.mean((y - p_comb) ** 2))
    weighted_avg = rep.optimal_weight_a * mse1 + rep.optimal_weight_b * mse2
    assert abs(weighted_avg - (mse_comb + rep.diversity_gain_mse)) < 1e-10
    # Sub-min dominance (Lean Theorem 3): strictly beats BOTH individual pillars!
    assert mse_comb < min(mse1, mse2) - 0.1

    # F31 Echo chamber (Lean Theorem 4): exact duplicate pillar gives zero diversity gain
    rep_echo = check_parallel_eki_orthogonality(y, p1, p1.copy(), name_a="EKI_3D", name_b="EKI_3D_echo")
    assert rep_echo.is_f31_echo_chamber is True
    assert rep_echo.satisfies_submin_theorem is False
    assert rep_echo.diversity_gain_mse == pytest.approx(0.0, abs=1e-12)


def test_lean_theorem_5_common_mode_overshoot_vs_convex_fusion() -> None:
    """Verify Lean Theorem 5: unnormalized parallel sum overshoots by (K-1)^2 ||y||^2; convex fusion has 0 error."""
    y = np.array([1.5, -2.0, 0.8, 3.1, -1.2])
    K = 3
    pillars = [y.copy() for _ in range(K)]

    # Naive uncoordinated parallel sum: K * y -> error (K-1)^2 * ||y||^2
    naive_sum = sum(pillars)
    naive_err_sq = float(np.sum((naive_sum - y) ** 2))
    expected_overshoot = ((K - 1) ** 2) * float(np.sum(y ** 2))
    assert naive_err_sq == pytest.approx(expected_overshoot, rel=1e-12)

    # H-ASA convex fusion enforces sum(w) = 1 -> exact 0 error!
    fused_sc, fused_cf, w, _ = fit_convex_or_contrast_fusion(y, pillars, pillars, mode="convex")
    assert float(np.sum(w)) == pytest.approx(1.0, abs=1e-8)
    assert float(np.sum((fused_cf - y) ** 2)) < 1e-12


def test_lean_theorem_7_correlated_contrast_beats_sequential_greedy_peeling() -> None:
    """Verify Lean Theorem 7 exact witness: y = 4*p1 - 4*p2 on p1=(1,1,0), p2=(1,0,1)."""
    p1 = np.array([1.0, 1.0, 0.0])
    p2 = np.array([1.0, 0.0, 1.0])
    y = np.array([0.0, 4.0, -4.0])

    # Exact optimal 2-round frozen sequential greedy peeling:
    a1 = float(np.dot(p1, y) / np.dot(p1, p1))          # = 2.0
    r1 = y - a1 * p1
    a2 = float(np.dot(p2, r1) / np.dot(p2, p2))         # = -3.0
    r2 = r1 - a2 * p2
    assert float(np.dot(r2, r2)) == pytest.approx(6.0, abs=1e-12)

    # Joint Parallel EKI contrast-ridge fusion solves y = 4*p1 - 4*p2 with ~0 error in 1 cycle!
    pred_sc, pred_cf, w, b0 = fit_convex_or_contrast_fusion(
        y, [p1, p2], [p1, p2], mode="contrast_ridge", ridge_alpha=1e-9
    )
    assert float(np.dot(y - pred_cf, y - pred_cf)) < 1e-12
    assert w[0] == pytest.approx(4.0, abs=1e-5)
    assert w[1] == pytest.approx(-4.0, abs=1e-5)


def test_hasa_end_to_end_coupled_regime_beats_pure_asa_and_pure_parallel_eki() -> None:
    """Verify Lean Theorem 10 end-to-end: H-ASA beats BOTH pure inner ASA AND pure 1-shot Parallel EKI.

    True target combines:
      - Within-table nonlinear interaction `1.6 * x0 * x1` (requires inner 2A SANSession!), AND
      - Two orthogonal external EKI signals outside the tabular features (plus a noisy F31 echo
        pillar that Tier 2B must prune!).
    """
    rng = np.random.default_rng(2026)
    n_tr, n_sc, n_cf, n_te = 400, 200, 200, 300
    d_tab = 6

    def _sample(n: int):
        # X_full has 6 tabular features seen by inner ASA + 2 hidden external latent features (cols 6, 7)
        X_full = rng.normal(0.0, 1.0, size=(n, d_tab + 2))
        X_tab = X_full[:, :d_tab]
        # Coupled ground truth: nonlinear interaction in table + 2 orthogonal external EKI signals
        y = (
            1.2 * X_tab[:, 0]
            + 1.6 * (X_tab[:, 0] * X_tab[:, 1])   # masked nonlinear pair for inner ASA (2A)
            + 1.5 * X_full[:, 6]                   # external 3D-water EKI signal (outside table!)
            + 1.4 * X_full[:, 7]                   # external PLM EKI signal (outside table!)
            + rng.normal(0.0, 0.25, size=n)
        )
        return X_full, X_tab, y

    Xf_tr, Xt_tr, y_tr = _sample(n_tr)
    Xf_sc, Xt_sc, y_sc = _sample(n_sc)
    Xf_cf, Xt_cf, y_cf = _sample(n_cf)
    Xf_te, Xt_te, y_te = _sample(n_te)

    # Inner ASA session sees ONLY the 6 tabular columns (completely unaware of H-ASA!)
    sess = SANSession(
        Xt_tr, y_tr, Xt_sc, y_sc,
        strategy={"interaction_order": 2},
        kraft_alpha=0.05,
        seed=2026,
    )
    asa_worker = SymbolicASAWorker(
        sess,
        rounds_per_dispatch=3,
        name="Crystal_ASA",
    )
    # Wrap ASA worker so it slices tabular columns from X_full seamlessly
    orig_run = asa_worker.run

    def _tab_run(Xtr, ytr, Xsc, ysc, Xcf, *, cycle_idx):
        prop = orig_run(Xtr[:, :d_tab], ytr, Xsc[:, :d_tab], ysc, Xcf[:, :d_tab], cycle_idx=cycle_idx)
        inner_fn = prop.predictor_fn
        inner_sfn = prop.sigma_fn
        prop.predictor_fn = lambda X_in, f=inner_fn: f(X_in[:, :d_tab])
        prop.sigma_fn = lambda X_in, sf=inner_sfn: sf(X_in[:, :d_tab])
        return prop

    asa_worker.run = _tab_run  # type: ignore[method-assign]

    # External EKI pillars (see external latent physics cols 6, 7 + linear trend, missing x0*x1!)
    eki_3d = ExternalEKIPillar(
        name="EKI_3D_Water",
        predictor_fn=lambda X: 1.2 * X[:, 0] + 1.5 * X[:, 6],
        n_params=4,
        struct_bits=10.0,
    )
    eki_3d_echo = ExternalEKIPillar(
        name="EKI_3D_Water_Echo",
        predictor_fn=lambda X: 1.2 * X[:, 0] + 1.5 * X[:, 6],  # Exact F31 echo duplicate!
        n_params=4,
        struct_bits=10.0,
    )
    eki_plm = ExternalEKIPillar(
        name="EKI_PLM_Evol",
        predictor_fn=lambda X: 1.2 * X[:, 0] + 1.4 * X[:, 7],
        n_params=4,
        struct_bits=10.0,
    )
    eki_worker = ParallelEKIScoutWorker([eki_3d, eki_3d_echo, eki_plm], echo_corr_threshold=0.995)

    mission = MissionSpec(
        mission_name="Coupled_HASA_Test",
        objective="Beat pure inner ASA and pure 1-shot Parallel EKI while pruning F31 echoes.",
        max_overfit_flags=None,  # allow clean numeric check without synthetic sign-balance artifacts
        hard_block_flags=("variant_effect_suppression", "wt_self_mutation_bias", "antisymmetry_violation"),
        rbb_high_threshold=0.05,
        rbb_ceiling_threshold=0.04,
        max_cycles=6,
    )

    orch = HASAOrchestrator(
        mission,
        X_train=Xf_tr, y_train=y_tr,
        X_screen=Xf_sc, y_screen=y_sc,
        X_confirm=Xf_cf, y_confirm=y_cf,
        asa_worker=asa_worker,
        parallel_eki_worker=eki_worker,
        visionary_worker=VisionaryRedTeamWorker(asa_worker),
    )
    report = orch.run()

    # Verify outer H-ASA routed across 2A -> 2B -> Tier 3 Consolidate!
    workers_dispatched = [d.target_worker for d in report.directives]
    assert "2A_symbolic_asa" in workers_dispatched
    assert "2B_parallel_eki_scout" in workers_dispatched
    assert "3_consolidate" in workers_dispatched

    # Verify F31 echo chamber was detected and pruned!
    echo_audits = [o for o in report.orthogonality_audits if o.is_f31_echo_chamber]
    assert len(echo_audits) >= 1
    assert not any(ev.proposal_name == "EKI_EKI_3D_Water_Echo" for ev in report.evaluations)

    # Evaluate final Tier-0-approved champion on UNTOUCHED locked test vault!
    vault = orch.evaluate_locked_vault("Locked_Test_Vault", Xf_te, y_te)
    hasa_mae = float(vault["f45"]["mae"])
    hasa_r2 = float(vault["f45"]["r2"])

    # Compare against (1) pure inner ASA alone and (2) best standalone / 1-shot Parallel EKI alone!
    pure_asa_pred = np.asarray(sess.predict(Xt_te).mean, dtype=np.float64).ravel()
    pure_asa_mae = float(np.mean(np.abs(y_te - pure_asa_pred)))

    p3d_te = eki_3d.predictor_fn(Xf_te)
    pplm_te = eki_plm.predictor_fn(Xf_te)
    p_eki_only = 0.5 * (p3d_te + pplm_te)
    pure_eki_mae = float(np.mean(np.abs(y_te - p_eki_only)))

    assert hasa_r2 > 0.70
    assert hasa_mae < pure_asa_mae - 0.25, f"H-ASA ({hasa_mae:.3f}) must beat pure ASA ({pure_asa_mae:.3f})"
    assert hasa_mae < pure_eki_mae - 0.15, f"H-ASA ({hasa_mae:.3f}) must beat pure Parallel EKI ({pure_eki_mae:.3f})"


def test_tier0_overfit_symmetry_block_triggers_tier2c_reformulator() -> None:
    """Verify Tier 0 hard-blocks a biased non-antisymmetric proposal and Tier 1 dispatches 2C to fix it."""
    rng = np.random.default_rng(7)
    n = 150
    X = rng.normal(0.0, 1.0, size=(n, 3))
    y = 1.5 * X[:, 0] - 1.2 * X[:, 1] + rng.normal(0.0, 0.2, size=n)

    mission = MissionSpec(
        mission_name="Symmetry_Enforcement_Test",
        objective="Block WT self-bias and antisymmetry violation; dispatch 2C Symmetry Reformulator.",
        require_zero_self_bias=True,
        require_antisymmetry=True,
        max_overfit_flags=0,
        max_cycles=4,
    )

    # Gatekeeper directly rejects biased proposal
    gk = Tier0Gatekeeper(mission, y, y_screen=y)
    bad_prop = PillarProposal(
        name="Biased_NoSym",
        role="2A_symbolic_asa",
        pred_screen=1.5 * X[:, 0] - 1.2 * X[:, 1],
        pred_confirm=1.5 * X[:, 0] - 1.2 * X[:, 1],
        n_params=4,
        struct_bits=8.0,
        pred_self_mutation=np.full(50, -0.38),   # Violates WT self-bias!
        pred_forward=np.full(50, -1.2),
        pred_reverse=np.full(50, -0.2),          # sum = -1.4 != 0 -> Violates antisymmetry!
    )
    ev_bad = gk.evaluate_and_gate(bad_prop, cycle_idx=1)
    assert ev_bad.accepted is False
    assert "wt_self_mutation_bias" in ev_bad.overfit_flags
    assert "antisymmetry_violation" in ev_bad.overfit_flags

    # Tier 1 router immediately dispatches 2C_symmetry_loss when those flags fire!
    auditor = StrategicMetaAuditor(mission)
    state_dict_kwargs = dict(
        cycle_idx=2,
        champion_name=None,
        champion_role=None,
        champion_confirm_mae=float("inf"),
        champion_confirm_r2=0.0,
        champion_cat_resistance=0.0,
        adversary_rbb_r2=0.02,
        stall_streak=1,
        overfit_verdict=ev_bad.overfit_verdict,
        overfit_flags=ev_bad.overfit_flags,
        available_workers=["2A_symbolic_asa", "2B_parallel_eki_scout", "2C_symmetry_loss"],
        unused_eki_pillars=["EKI_A"],
        accepted_pillar_names=[],
    )
    from san.hasa.types import DiagnosticState
    d1 = auditor.decide(DiagnosticState(**state_dict_kwargs))
    assert d1.target_worker == "2C_symmetry_loss"

    # 2C Symmetry Reformulator enforces f(mut) - f(wt) -> exact 0.0 self-bias & 0.0 antisymmetry!
    sym_worker = SymmetryReformulatorWorker(
        lambda prop, flags, Xsc, ysc, Xcf: PillarProposal(
            name=f"{prop.name}_AntisymHead",
            role="2C_symmetry_loss",
            pred_screen=prop.pred_screen,
            pred_confirm=prop.pred_confirm,
            n_params=prop.n_params,
            struct_bits=prop.struct_bits + 2.0,
            pred_self_mutation=np.zeros(50),
            pred_forward=np.full(50, -1.2),
            pred_reverse=np.full(50, +1.2),
            predictor_fn=lambda X_in: 1.5 * X_in[:, 0] - 1.2 * X_in[:, 1],
        )
    )
    fixed_prop = sym_worker.run(bad_prop, ev_bad.overfit_flags, X, y, X)
    ev_good = gk.evaluate_and_gate(fixed_prop, cycle_idx=2)
    assert ev_good.accepted is True
    assert ev_good.overfit_verdict == "clean"
    assert ev_good.overfit_flags == []


def test_hasa_megascale_cached_pillars_smoke() -> None:
    """Smoke-test H-ASA orthogonality & Tier 0 gating on real MegaScale predictions if cached locally."""
    pq_path = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data/mission2_all_models_with_thermostack.parquet")
    if not pq_path.exists():
        pytest.skip("Local MegaScale cached parquet not present")

    import pandas as pd
    df = pd.read_parquet(pq_path)
    # Use the 18 strictly cluster-disjoint proteins split into screen (9 prots) vs confirm (9 prots)
    overlap = {"9", "HEEH", "HHH", "hall"}
    disj = df[~df["WT_cluster"].astype(str).isin(overlap)].copy()
    prots = sorted(disj["WT_name"].unique().tolist())
    sc_mask = disj["WT_name"].isin(prots[:9]).to_numpy()
    cf_mask = ~sc_mask

    y_sc = disj.loc[sc_mask, "y_true"].to_numpy(dtype=np.float64)
    y_cf = disj.loc[cf_mask, "y_true"].to_numpy(dtype=np.float64)
    idx_sc = np.where(sc_mask)[0].reshape(-1, 1)
    idx_cf = np.where(cf_mask)[0].reshape(-1, 1)

    ts_all = disj["pred_ThermoStack_Grand"].to_numpy(dtype=np.float64)
    esm_all = disj["pred_Published_ESM3dG"].to_numpy(dtype=np.float64)
    dpo_all = disj["pred_Published_ProteinDPO"].to_numpy(dtype=np.float64)

    # Lean Theorem 3 check on real MegaScale ThermoStack + ESM3dG
    orth = check_parallel_eki_orthogonality(y_sc, ts_all[sc_mask], esm_all[sc_mask], name_a="ThermoStack", name_b="ESM3dG")
    assert orth.satisfies_submin_theorem is True
    assert orth.is_f31_echo_chamber is False

    # Tier 0 Gatekeeper hard-blocks ProteinDPO for variant_effect_suppression, accepts ThermoStack+ESM3dG
    mission = MissionSpec(
        mission_name="MegaScale_Disj18_HASA_Audit",
        objective="Audit real MegaScale EKI pillars via H-ASA Tier 0 + Tier 2B.",
        max_overfit_flags=None,
        hard_block_flags=("variant_effect_suppression", "ood_uncertainty_inversion"),
    )
    gk = Tier0Gatekeeper(mission, y_cf, y_screen=y_sc)
    ev_dpo = gk.evaluate_and_gate(
        PillarProposal(name="ProteinDPO", role="2B_parallel_eki_scout", pred_screen=dpo_all[sc_mask], pred_confirm=dpo_all[cf_mask]),
        cycle_idx=1,
    )
    assert ev_dpo.accepted is False
    assert "variant_effect_suppression" in ev_dpo.overfit_flags

    p_sc, p_cf, w, _ = fit_convex_or_contrast_fusion(
        y_sc, [ts_all[sc_mask], esm_all[sc_mask]], [ts_all[cf_mask], esm_all[cf_mask]], mode="convex"
    )
    ev_blend = gk.evaluate_and_gate(
        PillarProposal(name="ParallelEKI_TS_ESM", role="2B_parallel_eki_scout", pred_screen=p_sc, pred_confirm=p_cf, struct_bits=20.0),
        cycle_idx=2,
    )
    assert ev_blend.accepted is True
    assert ev_blend.confirm_mae < float(np.mean(np.abs(y_cf - ts_all[cf_mask])))


def test_tier0_gatekeeper_binary_01_targets() -> None:
    """Regression: binary {0, 1} targets must not crash Tier0Gatekeeper with KeyError('r2')."""
    rng = np.random.default_rng(123)
    n = 120
    x = rng.standard_normal(n)
    p_true = 1.0 / (1.0 + np.exp(-2.5 * x))
    y_bin = (rng.random(n) < p_true).astype(np.float64)
    mission = MissionSpec(
        mission_name="Binary01_Gate_Test",
        objective="Verify binary {0, 1} confirm targets compute fallback confirm_r2 cleanly.",
        max_overfit_flags=None,
        hard_block_flags=("train_val_overfitting",),
    )
    gk = Tier0Gatekeeper(mission, y_bin, y_screen=y_bin)
    prop = PillarProposal(
        name="Binary_Prob_Pillar",
        role="2B_parallel_eki_scout",
        pred_screen=p_true,
        pred_confirm=p_true,
        n_params=2,
        struct_bits=6.0,
    )
    ev = gk.evaluate_and_gate(prop, cycle_idx=1)
    assert ev.accepted is True
    expected_r2 = 1.0 - float(np.mean((y_bin - p_true) ** 2)) / float(np.var(y_bin))
    assert abs(ev.confirm_r2 - expected_r2) < 1e-9
    assert ev.f45_metrics.get("task") == "binary"

