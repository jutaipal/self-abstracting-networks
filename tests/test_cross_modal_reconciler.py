"""Tests for automatic OOD modality detection, DMS<->NMR cross-modal reconciliation & GIGO safety."""
from __future__ import annotations

import csv
import numpy as np

from san.hasa import (
    CrossModalReconciler,
    CrossModalReconciliationWorker,
    HASAOrchestrator,
    MissionSpec,
    ModalityChannel,
    ModalityFeatureInjector,
    MultiChannelCrossModalRouter,
    ParallelEKIScoutWorker,
    SymbolicASAWorker,
    build_cross_modal_pillar,
    compute_modality_balanced_weights,
    detect_cross_modal_ood,
    detect_cross_modal_ood_files,
    merge_cross_modal_models,
)
from san.session import SANSession, SessionBudget


def test_detect_cross_modal_ood_spots_all_four_regimes_automatically(tmp_path):
    rng = np.random.default_rng(401)
    # 1. i.i.d. datasets -> verdict == "iid", is_ood == False
    Xa = rng.normal(0, 1.0, (180, 6))
    Xb_iid = rng.normal(0, 1.0, (180, 6))
    rep_iid = detect_cross_modal_ood(Xa, Xb_iid, seed=401)
    assert rep_iid.verdict == "iid" and rep_iid.is_ood is False
    assert rep_iid.domain_oof_auc < 0.65

    # 2. Covariate shift (e.g. shifted assay/protein fold) -> "covariate_shift"
    Xb_shift = rng.normal(1.2, 1.6, (180, 6))
    rep_shift = detect_cross_modal_ood(Xa, Xb_shift, seed=401)
    assert rep_shift.verdict == "covariate_shift" and rep_shift.is_ood is True
    assert rep_shift.domain_oof_auc > 0.85

    # 3. Missing modality block (e.g. NMR columns are NaN in DMS file!) -> "missing_modality_block"
    Xb_miss = Xb_iid.copy()
    Xb_miss[:, 4:] = np.nan
    rep_miss = detect_cross_modal_ood(Xa, Xb_miss, seed=401)
    assert rep_miss.verdict == "missing_modality_block" and rep_miss.is_ood is True
    assert set(rep_miss.asymmetric_missing_cols) == {4, 5}

    # 4. File-level automatic detection on distinct DMS vs. NMR CSV files -> "distinct_modality_schema"
    dms_csv = tmp_path / "dms_assay.csv"
    nmr_csv = tmp_path / "nmr_relaxation.csv"
    with dms_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protein_id", "rsa", "ddg_fold", "protease_score"])
        for i in range(60):
            w.writerow([f"P{i}", f"{rng.uniform(0, 1):.3f}", f"{rng.normal(0, 1):.3f}", f"{rng.normal(0, 1):.3f}"])
    with nmr_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protein_id", "rsa", "cs_ca_ppm", "s2_order", "r2_r1"])
        for i in range(40):
            w.writerow([f"P{i}", f"{rng.uniform(0, 1):.3f}", f"{rng.normal(55, 2):.3f}", f"{rng.uniform(0.6, 0.95):.3f}", f"{rng.uniform(4, 12):.3f}"])

    rep_files = detect_cross_modal_ood_files(dms_csv, nmr_csv, seed=401)
    assert rep_files.verdict == "distinct_modality_schema" and rep_files.is_ood is True
    assert rep_files.schema_overlap < 0.5


def test_cross_modal_dms_nmr_bridge_nuisance_removal_ood_shrinkage_and_gigo():
    """Simulates protein-disjoint DMS + NMR:
      - Shared per-site structural anchor (8D: burial, contacts, secondary structure, frustration...)
      - NMR observables (2D: S^2 order param, Delta-CS) corrupted by spectrometer/pH nuisance shift!
      - Verifies nuisance stripping, protein-disjoint OOF bridge R^2, smooth OOD precision shrinkage,
        AND strict GIGO rejection when target modality is pure unrelated noise!
    """
    rng = np.random.default_rng(402)
    n_prot = 24
    sites_per_prot = 15
    n = n_prot * sites_per_prot
    groups = np.repeat(np.arange(n_prot), sites_per_prot)

    X_anchor = rng.normal(0, 1.0, (n, 8))
    # True physical NMR dynamics driven by anchor dims 0..2
    nmr_true = np.column_stack([
        0.9 * X_anchor[:, 0] - 0.6 * X_anchor[:, 1] + rng.normal(0, 0.25, n),
        -0.7 * X_anchor[:, 1] + 0.8 * X_anchor[:, 2] + rng.normal(0, 0.25, n),
    ])
    # Experimental NMR nuisance (pH / spectrometer field offset per protein!)
    ph_shift = np.repeat(rng.normal(0, 2.5, n_prot), sites_per_prot)[:, None]
    nmr_obs = nmr_true + np.hstack([1.4 * ph_shift, -1.1 * ph_shift])

    rec = CrossModalReconciler(min_oof_r2=0.10, use_topological_peeler=False, seed=402)
    rec.fit(X_anchor, nmr_obs, groups=groups, Z_target_nuisance=ph_shift)
    assert rec.report_ is not None
    assert not rec.gigo_rejected_
    assert rec.report_.target_nuisance_removed is True
    assert rec.report_.mean_oof_r2 > 0.75, f"Expected OOF bridge R^2 > 0.75, got {rec.report_.mean_oof_r2}"

    # Verify Kantorovich precision shrinkage: in-distribution anchor gets high precision,
    # far-OOD anchor (8 sigma away) smoothly shrinks toward 0!
    inj = ModalityFeatureInjector(rec)
    _, prec_id = inj.inject(rng.normal(0, 1.0, (40, 8)))
    _, prec_ood = inj.inject(rng.normal(8.0, 1.0, (40, 8)))
    assert float(np.mean(prec_id)) > 0.55
    assert float(np.mean(prec_ood)) < 0.05, f"Expected OOD precision shrinkage < 0.05, got {np.mean(prec_ood):.4f}"

    # Verify modality-balanced weights give rare modality proper weight without blowing up
    w_bal = compute_modality_balanced_weights([0] * 1000 + [1] * 20, max_weight_ratio=10.0)
    assert abs(float(np.mean(w_bal)) - 1.0) < 1e-6
    assert float(w_bal[-1] / w_bal[0]) <= 10.0 + 1e-6

    # Strict GIGO guard: completely unrelated pure-noise modality MUST be rejected!
    nmr_noise = rng.normal(0, 1.0, (n, 3))
    rec_gigo = CrossModalReconciler(min_oof_r2=0.08, seed=402).fit(X_anchor, nmr_noise, groups=groups)
    assert rec_gigo.gigo_rejected_ is True
    Z_hat_g, alpha_g = rec_gigo.predict_bridge_with_precision(X_anchor[:20])
    assert np.allclose(Z_hat_g, 0.0) and np.allclose(alpha_g, 0.0)


def test_build_cross_modal_pillar_integrates_into_hasa_orchestrator_safely():
    """End-to-end HASAOrchestrator test with sparse NMR on 35% of training proteins & 0% of confirm/test."""
    rng = np.random.default_rng(403)
    # 30 proteins split disjointly into train (16), screen (7), confirm (7)
    def _gen_prots(n_p: int):
        n = n_p * 18
        g = np.repeat(np.arange(n_p), 18)
        Xa = rng.normal(0, 1.0, (n, 6))
        # Latent NMR dynamics + slight noise
        nmr = np.column_stack([
            1.2 * Xa[:, 0] + 0.9 * Xa[:, 1] + rng.normal(0, 0.2, n),
            -0.8 * Xa[:, 2] + 1.1 * Xa[:, 3] + rng.normal(0, 0.2, n),
        ])
        y = 1.5 * nmr[:, 0] - 1.2 * nmr[:, 1] + rng.normal(0, 0.3, n)
        return Xa, nmr, y, g

    Xa_tr, nmr_tr, y_tr, g_tr = _gen_prots(16)
    Xa_sc, _, y_sc, _ = _gen_prots(7)
    Xa_cf, _, y_cf, _ = _gen_prots(7)

    # Only 6 of 16 training proteins have NMR measured; screen & confirm have ZERO NMR!
    obs_mask_tr = g_tr < 6
    nmr_tr_sparse = nmr_tr.copy()
    nmr_tr_sparse[~obs_mask_tr] = np.nan

    pil, rec, _ = build_cross_modal_pillar(
        Xa_tr, y_tr, Xa_sc, y_sc,
        X_target_obs_train=nmr_tr_sparse,
        obs_mask_train=obs_mask_tr,
        groups_train=g_tr,
        seed=403,
    )
    assert not rec.gigo_rejected_

    sess = SANSession(
        Xa_tr, y_tr, Xa_sc, y_sc,
        strategy={"interaction_order": 1},
        budget=SessionBudget(max_rounds=3),
        seed=403,
    )
    orch = HASAOrchestrator(
        MissionSpec(mission_name="dms_nmr_bridge", objective="Cross-modal DMS+NMR prediction", max_cycles=4),
        X_train=Xa_tr, y_train=y_tr,
        X_screen=Xa_sc, y_screen=y_sc,
        X_confirm=Xa_cf, y_confirm=y_cf,
        asa_worker=SymbolicASAWorker(sess, rounds_per_dispatch=2, warm_start_ridge_block=True),
        parallel_eki_worker=ParallelEKIScoutWorker([pil]),
    )
    rep = orch.run()
    assert rep.champion_eval is not None and rep.champion_eval.confirm_r2 > 0.90

    # Pure-noise auxiliary modality -> pillar cleanly abstains (zero overfitting!)
    nmr_garbage = rng.normal(0, 1.0, nmr_tr.shape)
    pil_g, rec_g, _ = build_cross_modal_pillar(
        Xa_tr, y_tr, Xa_sc, y_sc,
        X_target_obs_train=nmr_garbage,
        obs_mask_train=obs_mask_tr,
        groups_train=g_tr,
        seed=403,
    )
    assert rec_g.gigo_rejected_ is True
    assert pil_g.provenance["gigo_bridge_rejected"] is True


def test_multi_channel_router_keeps_native_granularity_and_uses_unpaired_nmr_proteins():
    """Separate native-granularity channels:
      - Anchor channel: 18 proteins x 12 sites (216 unique site rows)
      - NMR channel: 12 proteins x 12 sites (includes 6 UNPAIRED NMR-only proteins with zero DMS!)
      - DMS channel: 12 proteins x 12 sites x 5 mutations = 720 mutation rows (no 5x NMR duplication!)
    """
    rng = np.random.default_rng(404)
    prots_all = [f"P{i}" for i in range(18)]
    sites_all = list(range(12))

    # Anchor channel (all 18 proteins, unique sites)
    anc_ent, anc_site, anc_X = [], [], []
    true_nmr_by_key = {}
    for p in prots_all:
        for s in sites_all:
            x = rng.normal(0, 1.0, 6)
            anc_ent.append(p)
            anc_site.append(s)
            anc_X.append(x)
            true_nmr_by_key[(p, s)] = np.array([
                1.1 * x[0] - 0.8 * x[1] + rng.normal(0, 0.15),
                0.7 * x[2] + 0.9 * x[3] + rng.normal(0, 0.15),
            ])
    ch_anchor = ModalityChannel("anchor", np.vstack(anc_X), anc_ent, anc_site)

    # NMR channel: proteins P0..P11 (P0..P5 overlap DMS; P6..P11 are UNPAIRED NMR-only proteins!)
    nmr_ent, nmr_site, nmr_X, nmr_nuis = [], [], [], []
    for p in prots_all[:12]:
        ph = rng.normal(0, 2.0)
        for s in sites_all:
            nmr_ent.append(p)
            nmr_site.append(s)
            nmr_X.append(true_nmr_by_key[(p, s)] + np.array([1.2 * ph, -0.9 * ph]))
            nmr_nuis.append([ph])
    ch_nmr = ModalityChannel("nmr", np.vstack(nmr_X), nmr_ent, nmr_site, nuisance=np.array(nmr_nuis))

    # DMS channel: proteins P0..P5 (with NMR) + P12..P17 (NO NMR!), 5 mutations per site
    dms_ent, dms_site, dms_X = [], [], []
    for p in (prots_all[:6] + prots_all[12:]):
        for s in sites_all:
            for m in range(5):
                dms_ent.append(p)
                dms_site.append(s)
                dms_X.append(rng.normal(0, 1.0, 3))  # mutation-specific features
    ch_dms = ModalityChannel("dms", np.vstack(dms_X), dms_ent, dms_site)

    router = MultiChannelCrossModalRouter(min_oof_bridge_r2=0.10, use_topological_peeler=False, seed=404)
    router.fit(ch_anchor, [ch_nmr])
    # Must train on all 12*12 = 144 unique NMR sites (including the 6 unpaired NMR-only proteins!)
    assert router.reconcilers_["nmr"].report_.n_overlap_samples == 144
    assert router.reconcilers_["nmr"].report_.mean_oof_r2 > 0.85

    site_ctx, prec_map = router.build_site_context_for_channel(ch_dms)
    assert site_ctx.shape == (len(dms_ent), 6 + 2 + 1)
    # Observed NMR proteins (first 6*12*5 = 360 rows) get precision 1.0; missing NMR proteins get shrunk (0 < p < 1)!
    assert np.allclose(prec_map["nmr"][:360], 1.0)
    assert 0.5 < float(np.mean(prec_map["nmr"][360:])) < 0.99


def test_merge_cross_modal_models_same_target_and_cross_modal_residual():
    """Tests FULL-MODEL reconciliation & merging with small labeled stabilizing data + unlabeled OOD stabilizer:
      (A) same_target: merges two regime-specialist full models + rejects inverted decoy model, beating both!
      (B) cross_modal_residual: reconciles a full NMR model onto a full DMS model, improves untouched test R^2,
          shrinks smoothly far OOD, and strictly falls back to primary model on pure-noise auxiliary model!
    """
    rng = np.random.default_rng(405)

    # --- (A) Same-target OOD full-model merge with local regime gating & decoy rejection ---
    # Regime 1 (x[:, 0] < 0): buried core -> model_A accurate, model_B noisy
    # Regime 2 (x[:, 0] >= 0): dynamic loop -> model_B accurate, model_A noisy
    # Model C: inverted decoy -> MUST be rejected (weight == 0.0)!
    def _true_y(X):
        return 2.0 * X[:, 0] - 1.5 * X[:, 1] + 1.2 * X[:, 2]

    X_stab = rng.normal(0, 1.0, (160, 5))
    y_stab = _true_y(X_stab) + rng.normal(0, 0.25, 160)
    g_stab = np.repeat(np.arange(16), 10)
    X_unlab = rng.normal(0, 2.2, (200, 5))  # wider unlabeled OOD stabilizing manifold
    X_test = rng.normal(0, 1.0, (240, 5))
    y_test = _true_y(X_test) + rng.normal(0, 0.25, 240)

    def model_core(X):
        # Accurate on core (x0 < 0), distorted & scaled on loops (x0 >= 0)
        y = _true_y(X)
        bad = np.where(X[:, 0] >= 0, 3.0 * X[:, 3], 0.0)
        return 0.8 * (y + bad) + 1.5  # shifted scale & offset!

    def model_loop(X):
        # Accurate on loops (x0 >= 0), distorted on core (x0 < 0)
        y = _true_y(X)
        bad = np.where(X[:, 0] < 0, 3.0 * X[:, 4], 0.0)
        return 1.3 * (y + bad) - 2.0

    def model_poison_decoy(X):
        return -1.2 * _true_y(X) + 0.5

    merged = merge_cross_modal_models(
        {"core_dms": model_core, "loop_nmr_ddg": model_loop, "poison_decoy": model_poison_decoy},
        X_stab, y_stab,
        groups_stab=g_stab,
        X_unlab_stab=X_unlab,
        mode="same_target",
        enable_local_gating=True,
        seed=405,
    )
    rep = merged.report_
    assert "poison_decoy" in rep.rejected_models
    assert rep.model_weights["poison_decoy"] == 0.0
    assert rep.used_unlabeled_stabilizer is True
    assert rep.used_local_gating is True

    # Evaluate on completely untouched test data: merged strictly beats BOTH individual models!
    pred_m, unc_m = merged.predict_with_uncertainty(X_test)
    r2_merged = float(1.0 - np.mean((y_test - pred_m) ** 2) / np.var(y_test))
    best_indiv_oof = max(rep.oof_individual_r2["core_dms"], rep.oof_individual_r2["loop_nmr_ddg"])
    assert r2_merged > best_indiv_oof + 0.10 and r2_merged > 0.78, (
        f"Expected merged R^2 ({r2_merged:.4f}) to beat best individual ({best_indiv_oof:.4f}) by >0.10"
    )
    assert np.all(np.isfinite(unc_m)) and float(np.mean(unc_m)) > 0.0

    # --- (B) Cross-modal full-model reconciliation: full NMR model -> full DMS model residual ---
    # Primary DMS model captures static burial (x0, x1), misses dynamic loop rigidity predicted by full NMR model (x2, x3)!
    def full_dms_model(X):
        return 1.8 * X[:, 0] - 1.2 * X[:, 1]

    def full_nmr_model(X):
        return np.column_stack([
            1.4 * X[:, 2] - 0.6 * X[:, 3],
            0.5 * X[:, 2] + 1.3 * X[:, 3],
        ])

    def y_cross_true(X):
        z_nmr = full_nmr_model(X)
        return full_dms_model(X) + 1.1 * z_nmr[:, 0] - 0.8 * z_nmr[:, 1]

    y_s2 = y_cross_true(X_stab) + rng.normal(0, 0.25, len(X_stab))
    y_t2 = y_cross_true(X_test) + rng.normal(0, 0.25, len(X_test))

    rec_m = merge_cross_modal_models(
        {"dms_primary": full_dms_model, "nmr_dynamics": full_nmr_model},
        X_stab, y_s2,
        groups_stab=g_stab,
        X_unlab_stab=X_unlab,
        mode="cross_modal_residual",
        primary_model_name="dms_primary",
        seed=405,
    )
    assert rec_m.report_.gigo_fallback_to_primary is False
    # On purely linear cross-modal residual, neural stabilizer MUST collapse cleanly to 0 (no overfit!)
    assert rec_m.report_.used_neural_stabilizer is False
    r2_dms_only = float(1.0 - np.mean((y_t2 - full_dms_model(X_test)) ** 2) / np.var(y_t2))
    r2_reconciled = float(1.0 - np.mean((y_t2 - rec_m.predict(X_test)) ** 2) / np.var(y_t2))
    assert r2_reconciled > r2_dms_only + 0.35 and r2_reconciled > 0.91

    # --- (C) Nonlinear cross-modal residual (NMR S^2 * dCS folding curvature) -> Red Plenty Neural Stabilizer fires! ---
    def y_nl_true(X):
        z_nmr = full_nmr_model(X)
        return full_dms_model(X) + 1.8 * (z_nmr[:, 0] * z_nmr[:, 1])

    y_s3 = y_nl_true(X_stab) + rng.normal(0, 0.25, len(X_stab))
    y_t3 = y_nl_true(X_test) + rng.normal(0, 0.25, len(X_test))
    rec_nl = merge_cross_modal_models(
        {"dms_primary": full_dms_model, "nmr_dynamics": full_nmr_model},
        X_stab, y_s3,
        groups_stab=g_stab,
        X_unlab_stab=X_unlab,
        mode="cross_modal_residual",
        primary_model_name="dms_primary",
        enable_neural_stabilizer=True,
        seed=405,
    )
    assert rec_nl.report_.used_neural_stabilizer is True
    r2_nl_dms = float(1.0 - np.mean((y_t3 - full_dms_model(X_test)) ** 2) / np.var(y_t3))
    r2_nl_rec = float(1.0 - np.mean((y_t3 - rec_nl.predict(X_test)) ** 2) / np.var(y_t3))
    assert r2_nl_rec > r2_nl_dms + 0.25, f"Expected nonlinear neural stabilizer gain > 0.25: dms={r2_nl_dms:.3f}, rec={r2_nl_rec:.3f}"

    # Far-OOD safety: at 12 sigma away, reconciled model smoothly shrinks back toward primary DMS model!
    X_far = rng.normal(12.0, 1.0, (20, 5))
    diff_far = float(np.mean(np.abs(rec_m.predict(X_far) - full_dms_model(X_far))))
    diff_id = float(np.mean(np.abs(rec_m.predict(X_test[:20]) - full_dms_model(X_test[:20]))))
    assert diff_far < 0.35 * diff_id, f"Expected far-OOD shrinkage toward primary: far={diff_far:.3f}, id={diff_id:.3f}"

    # Strict GIGO fallback: if auxiliary full model outputs pure noise, reconciled model returns EXACT primary!
    def garbage_nmr_model(X):
        r_loc = np.random.default_rng(999)
        return r_loc.normal(0, 1.0, (len(X), 2))

    rec_gigo = merge_cross_modal_models(
        {"dms_primary": full_dms_model, "garbage_nmr": garbage_nmr_model},
        X_stab, y_s2,
        groups_stab=g_stab,
        mode="cross_modal_residual",
        primary_model_name="dms_primary",
        seed=405,
    )
    assert rec_gigo.report_.gigo_fallback_to_primary is True
    assert np.allclose(rec_gigo.predict(X_test), full_dms_model(X_test))

    # Strict F03 calibration-leak guard: even if primary has a large constant bias (+1.8),
    # a pure-noise auxiliary MUST NOT clear the GIGO gate via the intercept alone!
    def biased_dms_model(X):
        return full_dms_model(X) + 1.8

    rec_biased_gigo = merge_cross_modal_models(
        {"dms_biased": biased_dms_model, "garbage_nmr": garbage_nmr_model},
        X_stab, y_s2,
        groups_stab=g_stab,
        X_unlab_stab=X_unlab,
        mode="cross_modal_residual",
        primary_model_name="dms_biased",
        enable_neural_stabilizer=True,
        seed=405,
    )
    assert rec_biased_gigo.report_.gigo_fallback_to_primary is True
    assert rec_biased_gigo.report_.used_neural_stabilizer is False
    assert np.allclose(rec_biased_gigo.predict(X_test), biased_dms_model(X_test))

    # Verify direct 1-line conversion to ExternalEKIPillar for HASAOrchestrator!
    eki_pil = rec_m.to_eki_pillar("DMS_NMR_Reconciled_FullModel")
    assert eki_pil.name == "DMS_NMR_Reconciled_FullModel"
    assert np.allclose(eki_pil.predictor_fn(X_test[:10]), rec_m.predict(X_test[:10]))
    assert eki_pil.sigma_fn is not None and np.all(eki_pil.sigma_fn(X_test[:10]) > 0.0)


def test_hasa_orchestrator_automatically_dispatches_2e_cross_modal_reconcile_worker():
    """Verifies StrategicMetaAuditor + HASAOrchestrator automatically invoke 2E_cross_modal_reconcile:
      - Crystal fits linear DMS burial features (x0, x1) -> stalls around R^2 ~ 0.45.
      - StrategicMetaAuditor dispatches CrossModalReconciliationWorker with full NMR dynamics model
        + unlabeled OOD stabilizer -> Red Plenty Neural Stabilizer unlocks confirm R^2 > 0.85!
      - With a pure-noise NMR model -> 2E cleanly abstains via GIGO and Crystal stays untouched!
    """
    rng = np.random.default_rng(406)
    X_tr = rng.normal(0, 1.0, (220, 5))
    X_sc = rng.normal(0, 1.0, (160, 5))
    X_cf = rng.normal(0, 1.0, (160, 5))
    X_unlab = rng.normal(0, 2.0, (180, 5))

    def nmr_model(X):
        return np.column_stack([1.2 * X[:, 2] - 0.5 * X[:, 3], 0.4 * X[:, 2] + 1.3 * X[:, 3]])

    def y_fn(X):
        z = nmr_model(X)
        return 1.6 * X[:, 0] - 1.3 * X[:, 1] + 1.5 * (z[:, 0] * z[:, 1])

    y_tr = y_fn(X_tr) + rng.normal(0, 0.25, len(X_tr))
    y_sc = y_fn(X_sc) + rng.normal(0, 0.25, len(X_sc))
    y_cf = y_fn(X_cf) + rng.normal(0, 0.25, len(X_cf))

    sess = SANSession(
        X_tr, y_tr, X_sc, y_sc,
        strategy={"interaction_order": 1},
        budget=SessionBudget(max_rounds=2),
        seed=406,
    )
    cm_worker = CrossModalReconciliationWorker(
        {"nmr_dynamics": nmr_model},
        mode="cross_modal_residual",
        X_unlab_stab=X_unlab,
        enable_neural_stabilizer=True,
        seed=406,
    )
    orch = HASAOrchestrator(
        MissionSpec(mission_name="auto_2e_cross_modal", objective="Automatic 2E DMS+NMR reconciliation", max_cycles=5, rbb_high_threshold=0.95),
        X_train=X_tr, y_train=y_tr,
        X_screen=X_sc, y_screen=y_sc,
        X_confirm=X_cf, y_confirm=y_cf,
        asa_worker=SymbolicASAWorker(sess, rounds_per_dispatch=2, warm_start_ridge_block=True),
        cross_modal_worker=cm_worker,
    )
    rep = orch.run()
    dispatched = [d.target_worker for d in rep.directives]
    assert "2E_cross_modal_reconcile" in dispatched, f"2E was not dispatched: {dispatched}"
    assert cm_worker.last_ood_report_ is not None
    assert cm_worker.last_reconciled_model_ is not None
    assert cm_worker.last_reconciled_model_.report_.used_neural_stabilizer is True
    assert rep.champion_eval is not None and rep.champion_eval.confirm_r2 > 0.85

    # Pure-noise auxiliary model -> 2E GIGO abstains cleanly, Crystal champion remains intact!
    sess_g = SANSession(
        X_tr, y_tr, X_sc, y_sc,
        strategy={"interaction_order": 1},
        budget=SessionBudget(max_rounds=2),
        seed=406,
    )
    cm_gigo = CrossModalReconciliationWorker(
        {"garbage_nmr": lambda X: np.random.default_rng(123).normal(0, 1.0, (len(X), 2))},
        mode="cross_modal_residual",
        seed=406,
    )
    orch_g = HASAOrchestrator(
        MissionSpec(mission_name="auto_2e_gigo", objective="2E GIGO abstention", max_cycles=4, rbb_high_threshold=0.95),
        X_train=X_tr, y_train=y_tr,
        X_screen=X_sc, y_screen=y_sc,
        X_confirm=X_cf, y_confirm=y_cf,
        asa_worker=SymbolicASAWorker(sess_g, rounds_per_dispatch=2, warm_start_ridge_block=True),
        cross_modal_worker=cm_gigo,
    )
    rep_g = orch_g.run()
    assert cm_gigo.last_reconciled_model_ is not None
    assert cm_gigo.last_reconciled_model_.report_.gigo_fallback_to_primary is True
    assert rep_g.fluid_name is None and rep_g.champion_role != "2E_cross_modal_reconcile"


def test_deterministic_schwartz_rkhs_stabilizer_8d_sparse_linear_collapse_and_ood_decay():
    """Verifies the deterministic Two-Stage Pure-Math Stabilizer (Schwartz Hermite-Gaussian + Analytic RBF-RKHS):
      1. Pure linear residual -> BOTH Schwartz & RKHS collapse cleanly (`stabilizer_kind == "none"`).
      2. High-D (8D) sparse bilinear + radial interaction -> recovers ID R^2 > 0.92 and emits symbolic terms.
      3. Curved sin + Gaussian residual -> bit-for-bit deterministic across seeds when folds are fixed.
      4. Far-OOD (8 sigma) drift from primary is < 0.02 (provable Schwartz super-exponential decay!).
    """
    rng = np.random.default_rng(407)
    n_s = 180
    g_s = np.repeat(np.arange(18), 10)
    X_s = rng.normal(0, 1.0, (n_s, 10))
    X_u = rng.normal(0, 2.5, (240, 10))
    X_id = rng.normal(0, 1.0, (300, 10))
    X_far = rng.normal(8.0, 1.0, (120, 10))

    p_fn = lambda X: 1.8 * X[:, 0] - 1.2 * X[:, 1]
    a_2d = lambda X: np.column_stack([1.3 * X[:, 2] - 0.5 * X[:, 3], 0.4 * X[:, 2] + 1.2 * X[:, 3]])
    a_8d = lambda X: X[:, 2:10]

    # (1) Pure linear residual -> MUST collapse both stages to "none"!
    y_lin_s = p_fn(X_s) + 1.2 * a_2d(X_s)[:, 0] - 0.9 * a_2d(X_s)[:, 1] + rng.normal(0, 0.25, n_s)
    m_lin = merge_cross_modal_models(
        {"primary": p_fn, "aux": a_2d}, X_s, y_lin_s, groups_stab=g_s, X_unlab_stab=X_u,
        mode="cross_modal_residual", primary_model_name="primary", enable_neural_stabilizer=True, seed=407,
    )
    assert m_lin.report_.used_neural_stabilizer is False
    assert m_lin.report_.stabilizer_kind == "none"

    # (2) High-D (8D) sparse bilinear + radial interaction -> Schwartz/RKHS recovers ID R^2 > 0.92!
    y_8d_fn = lambda X: p_fn(X) + 1.8 * np.tanh(0.8 * X[:, 2] * X[:, 3]) - 1.2 * np.exp(-0.5 * X[:, 4] ** 2)
    y_8d_s = y_8d_fn(X_s) + rng.normal(0, 0.25, n_s)
    y_8d_id = y_8d_fn(X_id) + rng.normal(0, 0.25, len(X_id))
    m_8d = merge_cross_modal_models(
        {"primary": p_fn, "aux": a_8d}, X_s, y_8d_s, groups_stab=g_s, X_unlab_stab=X_u,
        mode="cross_modal_residual", primary_model_name="primary", enable_neural_stabilizer=True, seed=407,
    )
    assert m_8d.report_.used_neural_stabilizer is True
    assert "schwartz" in m_8d.report_.stabilizer_kind
    assert len(m_8d.report_.stabilizer_top_terms) >= 1
    assert any("z0*z1" in t for t in m_8d.report_.stabilizer_top_terms), m_8d.report_.stabilizer_top_terms
    r2_8d = float(1.0 - np.mean((y_8d_id - m_8d.predict(X_id)) ** 2) / np.var(y_8d_id))
    assert r2_8d > 0.92, f"Expected 8D sparse interaction ID R^2 > 0.92, got {r2_8d:.4f}"
    # Far-OOD (8 sigma) super-exponential decay back to exact primary!
    drift_far = float(np.mean(np.abs(m_8d.predict(X_far) - p_fn(X_far))))
    assert drift_far < 0.02, f"Expected 8-sigma far-OOD drift < 0.02, got {drift_far:.4f}"

    # (3) Curved sin + Gaussian -> RKHS recovers ID R^2 > 0.95 & is bit-for-bit deterministic!
    y_curv_fn = lambda X: p_fn(X) + 1.8 * np.sin(1.3 * a_2d(X)[:, 0]) + 1.1 * np.exp(-0.5 * a_2d(X)[:, 1] ** 2)
    y_curv_s = y_curv_fn(X_s) + rng.normal(0, 0.25, n_s)
    y_curv_id = y_curv_fn(X_id) + rng.normal(0, 0.25, len(X_id))
    m_c1 = merge_cross_modal_models(
        {"primary": p_fn, "aux": a_2d}, X_s, y_curv_s, groups_stab=g_s, X_unlab_stab=X_u,
        mode="cross_modal_residual", primary_model_name="primary", enable_neural_stabilizer=True, seed=101,
    )
    m_c2 = merge_cross_modal_models(
        {"primary": p_fn, "aux": a_2d}, X_s, y_curv_s, groups_stab=g_s, X_unlab_stab=X_u,
        mode="cross_modal_residual", primary_model_name="primary", enable_neural_stabilizer=True, seed=202,
    )
    r2_curv = float(1.0 - np.mean((y_curv_id - m_c1.predict(X_id)) ** 2) / np.var(y_curv_id))
    assert r2_curv > 0.95, f"Expected curved RKHS ID R^2 > 0.95, got {r2_curv:.4f}"
    # Different seeds still yield tiny/zero variance (identical basis + landmarks; only fold shuffle differs)
    r2_curv2 = float(1.0 - np.mean((y_curv_id - m_c2.predict(X_id)) ** 2) / np.var(y_curv_id))
    assert abs(r2_curv - r2_curv2) < 0.005, f"Expected near-zero seed variance: {r2_curv:.4f} vs {r2_curv2:.4f}"
    # Same folds + same data -> bit-for-bit identical predictions!
    m_c1_repeat = merge_cross_modal_models(
        {"primary": p_fn, "aux": a_2d}, X_s, y_curv_s, groups_stab=g_s, X_unlab_stab=X_u,
        mode="cross_modal_residual", primary_model_name="primary", enable_neural_stabilizer=True, seed=101,
    )
    assert np.array_equal(m_c1.predict(X_id), m_c1_repeat.predict(X_id))

    # (4) Scale-invariance check for `same_target`: rescaling y by 0.01x produces identical simplex weights!
    y_st = p_fn(X_s) + rng.normal(0, 0.3, n_s)
    m_st1 = merge_cross_modal_models(
        {"strong": lambda X: p_fn(X), "weak": lambda X: 0.4 * X[:, 0] + rng.normal(0, 0.0, len(X))},
        X_s, y_st, groups_stab=g_s, mode="same_target", enable_local_gating=False, seed=407,
    )
    m_st2 = merge_cross_modal_models(
        {"strong": lambda X: p_fn(X), "weak": lambda X: 0.4 * X[:, 0]},
        X_s, 0.01 * y_st, groups_stab=g_s, mode="same_target", enable_local_gating=False, seed=407,
    )
    assert abs(m_st1.report_.model_weights["strong"] - m_st2.report_.model_weights["strong"]) < 0.02
    assert m_st2.report_.model_weights["strong"] > 0.90
