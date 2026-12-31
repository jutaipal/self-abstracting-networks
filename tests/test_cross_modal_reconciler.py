"""Tests for automatic OOD modality detection, DMS<->NMR cross-modal reconciliation & GIGO safety."""
from __future__ import annotations

import csv
import numpy as np

from san.hasa import (
    CrossModalReconciler,
    HASAOrchestrator,
    MissionSpec,
    ModalityFeatureInjector,
    ParallelEKIScoutWorker,
    SymbolicASAWorker,
    build_cross_modal_pillar,
    compute_modality_balanced_weights,
    detect_cross_modal_ood,
    detect_cross_modal_ood_files,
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
