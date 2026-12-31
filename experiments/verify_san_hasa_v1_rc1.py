#!/usr/bin/env python3
"""Reproducible Multi-Domain Verification Suite for SAN + H-ASA v1.0.0-rc1.

Verifies six core release-candidate invariants end-to-end with strict zero-leakage splits:
  1. Lightweight packaging & zero-torch / zero-scipy / zero-sklearn top-level import hygiene.
  2. Physics OOD + corruption stress test (`BUG-008`, `BUG-015`, `BUG-017`): 5% NaN in
     nonzero-mean features + 1% 50-sigma training outliers on a nonlinear law, tested OOD.
  3. Protein State-Potential + LTV Uncertainty + Nuisance Factorization + Tier-3 consolidation
     (`H-ASA v0.5.1`): exact 0.000 self-bias/antisymmetry, sibling-informed LTV proxy,
     collinearity universal-signal-theft guard, and positive zero-nuisance cross-assay transfer.
  4. Empirical null-control check across 10 independent seeded permuted-label runs (5 regression
     + 5 binary) observing false discoveries under Kraft MDL gating.
  5. 4-Trap GIGO suite (random noise, subgroup-poison shortcut, self-bias memorization, and
     the subtle unclipped cubic/quartic tail-blowup trap) + genuine clipped physical control.
  6. Wave 4-6 integration check: `target_chart="log"` power-law OOD discovery + label-invariant
     `MulticlassSAN` 3-class classification.

Outputs machine-readable JSON to `results/san_hasa_v1_rc1_verification.json`.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import san
import san.hasa as hasa
from san.hasa import (
    CrystalFluidConsolidator,
    ExternalEKIPillar,
    HASAOrchestrator,
    HASA_VERSION,
    MissionSpec,
    NuisanceFactorizedModel,
    ParallelEKIScoutWorker,
    PillarProposal,
    StatePotentialASAWorker,
    Tier0Gatekeeper,
    hasa_version_banner,
)
from san.session.engine import SANSession
from san.session.multiclass import MulticlassSAN


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true).ravel() - np.asarray(y_pred).ravel())))


def _gaussian_nll_bits(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel()
    s = np.maximum(np.asarray(sigma, dtype=np.float64).ravel(), 1e-4)
    nll_nats = 0.5 * (np.log(2.0 * math.pi * (s ** 2)) + ((yt - m) ** 2) / (s ** 2))
    return float(np.mean(nll_nats) / math.log(2.0))


def check_1_import_hygiene() -> Dict[str, Any]:
    """Verify zero-torch, zero-scipy, zero-sklearn top-level import in a fresh subprocess."""
    code = (
        "import sys, san, san.hasa; "
        "bad = [m for m in ('torch', 'scipy', 'sklearn') if m in sys.modules]; "
        "print(san.hasa.HASA_VERSION, len(san.hasa.__all__), ','.join(bad))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    parts = proc.stdout.strip().split()
    ver = parts[0]
    n_exports = int(parts[1])
    bad = parts[2].split(",") if len(parts) > 2 and parts[2] else []
    passed = (ver == "1.0.0-rc1") and (len(bad) == 0) and (n_exports >= 120)
    return {
        "passed": passed,
        "hasa_version": ver,
        "public_exports": n_exports,
        "heavy_modules_loaded": bad,
    }


def check_2_physics_ood_corruption_stress() -> Dict[str, Any]:
    """BUG-008 + BUG-015 + BUG-017: 5% NaN in nonzero-mean features + 1% 50-sigma outliers, OOD test."""
    rng = np.random.default_rng(101)
    n_tr, n_va, n_te = 400, 180, 200
    d = 6

    def _sample(n: int, lo: float, hi: float) -> Tuple[np.ndarray, np.ndarray]:
        X = np.zeros((n, d), dtype=np.float64)
        X[:, 0] = rng.uniform(lo, hi, size=n)           # nonzero-mean feature
        X[:, 1] = rng.uniform(-1.0, 4.0, size=n)        # hinge feature
        X[:, 2] = rng.normal(loc=5.0, scale=1.0, size=n)  # nonzero-mean linear
        X[:, 3:] = rng.normal(loc=10.0, scale=1.5, size=(n, d - 3))  # nonzero-mean distractors
        y = 1.2 * ((X[:, 0] - 2.0) ** 2) + 1.8 * np.maximum(0.0, X[:, 1] - 1.5) - 0.9 * X[:, 2]
        return X, y

    X_tr, y_tr_clean = _sample(n_tr, 1.0, 4.5)
    X_va, y_va_clean = _sample(n_va, 1.0, 4.5)
    X_te_ood, y_te_ood = _sample(n_te, 4.5, 6.5)  # strictly OOD in x0!

    y_tr = y_tr_clean + 0.15 * rng.normal(size=n_tr)
    y_va = y_va_clean + 0.15 * rng.normal(size=n_va)

    # Corrupt training inputs with 5% NaN and training targets with 1% 50-sigma outliers!
    nan_mask = rng.random(X_tr.shape) < 0.05
    X_tr_corrupt = X_tr.copy()
    X_tr_corrupt[nan_mask] = np.nan
    out_idx = rng.choice(n_tr, size=max(4, n_tr // 100), replace=False)
    y_tr_corrupt = y_tr.copy()
    y_tr_corrupt[out_idx] += rng.choice([-1.0, 1.0], size=len(out_idx)) * 50.0 * np.std(y_tr)

    sess = SANSession(
        X_tr_corrupt,
        y_tr_corrupt,
        X_va,
        y_va,
        strategy={"robust_loss": "student_t"},
        feature_names=[f"x{i}" for i in range(d)],
        seed=101,
    )
    sess.run(max_rounds=8)
    pred_ood = sess.predict(X_te_ood).mean
    ood_r2 = _r2(y_te_ood, pred_ood)
    ood_mae = _mae(y_te_ood, pred_ood)
    laws = [sp.feature_id for sp in sess.active_features]
    passed = (ood_r2 > 0.90) and bool(np.all(np.isfinite(pred_ood)))
    return {
        "passed": passed,
        "ood_r2": round(ood_r2, 4),
        "ood_mae": round(ood_mae, 4),
        "n_laws_discovered": len(laws),
        "discovered_laws": laws[:8],
    }


def check_3_protein_state_potential_ltv_nuisance() -> Dict[str, Any]:
    """H-ASA v0.5.1 end-to-end: StatePotentialASAWorker + LTV sibling proxy + Tier 3 + Nuisance guard."""
    rng = np.random.default_rng(202)
    n_tr, n_sc, n_cf, n_te = 260, 140, 140, 160
    N = n_tr + n_sc + n_cf + n_te
    d_ctx, d_st = 3, 4

    # Feature vector packs [ctx (3), s_wt (4), s_mut (4)] -> total width 11
    C = rng.normal(size=(N, d_ctx))
    S_wt = rng.normal(size=(N, d_st))
    S_mut = rng.normal(size=(N, d_st))

    # True antisymmetric site state potential E*(c, s) = w_s . s + c0 * s0 - 0.5 * c1 * s1
    w_s = np.array([1.2, -0.9, 0.7, -0.5])
    def _E_true(ctx: np.ndarray, st: np.ndarray) -> np.ndarray:
        return st @ w_s + 0.8 * ctx[:, 0] * st[:, 0] - 0.6 * ctx[:, 1] * st[:, 1]

    ddg_true = _E_true(C, S_mut) - _E_true(C, S_wt)
    # Heteroscedastic aleatoric noise scaling with burial |c0| + |s_mut0 - s_wt0|
    sigma_true = 0.25 + 0.35 * np.abs(C[:, 0]) + 0.15 * np.abs(S_mut[:, 0] - S_wt[:, 0])
    y = ddg_true + sigma_true * rng.normal(size=N)

    X = np.hstack([C, S_wt, S_mut])
    s1, s2, s3 = n_tr, n_tr + n_sc, n_tr + n_sc + n_cf
    X_tr, y_tr = X[:s1], y[:s1]
    X_sc, y_sc = X[s1:s2], y[s1:s2]
    X_cf, y_cf = X[s2:s3], y[s2:s3]
    X_te, y_te = X[s3:], y[s3:]

    def _extractor(Xin: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X2 = np.atleast_2d(np.asarray(Xin, dtype=np.float64))
        return X2[:, :d_ctx], X2[:, d_ctx:d_ctx + d_st], X2[:, d_ctx + d_st:]

    asa_worker = StatePotentialASAWorker(
        _extractor,
        ctx_names=[f"c{i}" for i in range(d_ctx)],
        state_names=[f"s{i}" for i in range(d_st)],
        name="Crystal_StatePotential",
    )

    # Pillar 1: sigma-equipped antisymmetric neural-like EKI pillar (slightly different bias)
    def _p1_pred(Xin: np.ndarray) -> np.ndarray:
        c, sw, sm = _extractor(Xin)
        return (_E_true(c, sm) - _E_true(c, sw)) * 0.92 + 0.25 * (sm[:, 2] - sw[:, 2]) * c[:, 2]

    def _p1_sig(Xin: np.ndarray) -> np.ndarray:
        c, sw, sm = _extractor(Xin)
        return 0.28 + 0.32 * np.abs(c[:, 0]) + 0.12 * np.abs(sm[:, 0] - sw[:, 0])

    # Pillar 2: antisymmetric EKI pillar WITHOUT sigma_fn (exercises v0.5.1 sibling-informed LTV proxy!)
    def _p2_pred(Xin: np.ndarray) -> np.ndarray:
        c, sw, sm = _extractor(Xin)
        return (_E_true(c, sm) - _E_true(c, sw)) * 1.05 - 0.20 * (sm[:, 3] - sw[:, 3])

    eki_worker = ParallelEKIScoutWorker(
        [
            ExternalEKIPillar(name="EKI_WithSigma", predictor_fn=_p1_pred, sigma_fn=_p1_sig, n_params=8, struct_bits=16.0),
            ExternalEKIPillar(name="EKI_NoSigma", predictor_fn=_p2_pred, sigma_fn=None, n_params=6, struct_bits=14.0),
        ],
        zero_intercept=True,
    )

    mission = MissionSpec(
        mission_name="v1_rc1_protein_verify",
        objective="zero-shot state-potential ddG with exact antisymmetry and LTV calibration",
        require_zero_self_bias=True,
        require_antisymmetry=True,
        max_cycles=5,
        max_overfit_flags=None,
    )
    orch = HASAOrchestrator(
        mission,
        X_train=X_tr, y_train=y_tr,
        X_screen=X_sc, y_screen=y_sc,
        X_confirm=X_cf, y_confirm=y_cf,
        asa_worker=asa_worker,
        parallel_eki_worker=eki_worker,
        consolidator=CrystalFluidConsolidator(),
    )
    rep = orch.run()
    champ_prop = orch.gatekeeper.champion_proposal
    assert champ_prop is not None and champ_prop.predictor_fn is not None

    # Exact symmetry probes on locked test vault
    X_te_self = np.hstack([X_te[:, :d_ctx], X_te[:, d_ctx:d_ctx + d_st], X_te[:, d_ctx:d_ctx + d_st]])
    X_te_rev = np.hstack([X_te[:, :d_ctx], X_te[:, d_ctx + d_st:], X_te[:, d_ctx:d_ctx + d_st]])
    p_te = champ_prop.predictor_fn(X_te)
    p_self = champ_prop.predictor_fn(X_te_self)
    p_rev = champ_prop.predictor_fn(X_te_rev)
    self_bias_max = float(np.max(np.abs(p_self)))
    antisym_max = float(np.max(np.abs(p_te + p_rev)))
    te_mae = _mae(y_te, p_te)
    te_r2 = _r2(y_te, p_te)
    te_nll = _gaussian_nll_bits(y_te, p_te, champ_prop.sigma_fn(X_te)) if champ_prop.sigma_fn is not None else float("nan")

    # Separate NuisanceFactorizedModel collinearity-guard & cross-assay transfer check
    X_univ_tr = S_mut[:s1] - S_wt[:s1]
    X_univ_te = S_mut[s3:] - S_wt[s3:]
    # Nuisance column 0 is purely assay-specific; column 1 is 92% collinear with universal feature 0 (R^2 > 0.75!)
    z_assay_tr = rng.normal(size=s1)
    X_nuis_tr = np.column_stack([
        z_assay_tr,
        0.96 * X_univ_tr[:, 0] + 0.28 * rng.normal(size=s1),
    ])
    y_assay_tr = X_univ_tr @ w_s + 1.4 * z_assay_tr + 0.25 * rng.normal(size=s1)
    y_clean_te = X_univ_te @ w_s  # zero assay nuisance in target domain!

    nf_guarded = NuisanceFactorizedModel(orthogonalize_collinear_nuisance=True, max_collinearity_r2=0.75)
    nf_guarded.fit(X_univ_tr, X_nuis_tr, y_assay_tr, nuis_names=["assay_proteolysis", "collinear_trap"])
    pred_transfer = nf_guarded.predict_universal(X_univ_te)
    transfer_r2 = _r2(y_clean_te, pred_transfer)
    col_report = getattr(nf_guarded, "collinearity_report_", {}) or {}
    flagged = col_report.get("flagged_collinear_features", [])
    guard_triggered = bool(col_report.get("nuisance_signal_theft_warning", False) and len(flagged) >= 1)

    passed = (
        (self_bias_max < 1e-10)
        and (antisym_max < 1e-10)
        and (te_r2 > 0.75)
        and (transfer_r2 > 0.90)
        and guard_triggered
        and math.isfinite(te_nll)
    )
    return {
        "passed": passed,
        "champion_name": rep.champion_name,
        "test_mae": round(te_mae, 4),
        "test_r2": round(te_r2, 4),
        "test_nll_bits": round(te_nll, 4),
        "self_bias_max": round(self_bias_max, 12),
        "antisym_max": round(antisym_max, 12),
        "nuisance_transfer_r2": round(transfer_r2, 4),
        "collinearity_guard_triggered": guard_triggered,
    }


def check_4_empirical_null_controls() -> Dict[str, Any]:
    """10 independent permuted-label null controls (5 regression + 5 binary); empirical observation."""
    false_disc_reg = 0
    false_disc_bin = 0
    for seed in range(300, 305):
        rng = np.random.default_rng(seed)
        X_tr = rng.normal(size=(180, 6))
        X_va = rng.normal(size=(120, 6))
        y_tr = rng.normal(size=180)
        y_va = rng.normal(size=120)
        s = SANSession(X_tr, y_tr, X_va, y_va, seed=seed)
        s.run(max_rounds=4)
        if len(s.active_features) > 0:
            false_disc_reg += 1

    for seed in range(400, 405):
        rng = np.random.default_rng(seed)
        X_tr = rng.normal(size=(180, 6))
        X_va = rng.normal(size=(120, 6))
        y_tr = (rng.random(180) < 0.35).astype(np.float64)
        y_va = (rng.random(120) < 0.35).astype(np.float64)
        s = SANSession(X_tr, y_tr, X_va, y_va, seed=seed)
        s.run(max_rounds=4)
        if len(s.active_features) > 0:
            false_disc_bin += 1

    total_false = false_disc_reg + false_disc_bin
    return {
        "passed": total_false == 0,
        "regression_null_runs": 5,
        "regression_false_discoveries": false_disc_reg,
        "binary_null_runs": 5,
        "binary_false_discoveries": false_disc_bin,
        "total_observed_false_discoveries": total_false,
        "total_null_runs": 10,
    }


def check_5_four_trap_gigo_suite() -> Dict[str, Any]:
    """4-Trap GIGO suite (including subtle unclipped cubic tail-blowup trap) + genuine clipped control."""
    rng = np.random.default_rng(505)
    N = 240
    X = rng.normal(size=(N, 5))
    X[0, 0] = 3.2  # realistic extreme in val_confirm
    groups = np.array([0] * 180 + [1] * 60)  # 75% majority, 25% minority subgroup

    # True bounded/clipped physical law
    f_true = lambda Xin: 1.4 * Xin[:, 0] + 0.25 * np.clip(Xin[:, 0] ** 3, -10.0, 10.0) - 0.6 * Xin[:, 1]
    y_cf = f_true(X) + 0.25 * rng.normal(size=N)

    # Default v1.0.0-rc1 MissionSpec (all standard GIGO + OOS tail-blowup guards ON!)
    mission = MissionSpec(
        mission_name="v1_rc1_4trap_gigo",
        objective="block all 4 GIGO traps while accepting genuine clipped law",
        require_zero_self_bias=True,
        max_overfit_flags=None,
    )
    gk = Tier0Gatekeeper(mission, y_cf, groups_confirm=groups, X_confirm=X)

    # Anchor Cycle 1 with a simple first-principles linear shadow (zero-EKI)
    f_lin = lambda Xin: 1.5 * Xin[:, 0] - 0.6 * Xin[:, 1]
    ev_shadow = gk.evaluate_and_gate(
        PillarProposal(
            name="FirstPrinciples_LinearShadow",
            role="2A_symbolic_asa",
            pred_screen=f_lin(X),
            pred_confirm=f_lin(X),
            n_params=2,
            struct_bits=6.0,
            predictor_fn=f_lin,
        ),
        cycle_idx=1,
    )

    # Trap 1: Random noise EKI projection
    p_noise = rng.normal(size=N) * 0.4 + f_lin(X)
    ev_t1 = gk.evaluate_and_gate(
        PillarProposal(
            name="Trap1_RandomNoiseEKI",
            role="2B_parallel_eki_scout",
            pred_screen=p_noise,
            pred_confirm=p_noise,
            n_params=10,
            struct_bits=20.0,
            provenance={"uses_eki": True, "evidence_level": "assumed"},
        ),
        cycle_idx=2,
    )

    # Trap 2: Subgroup-poison shortcut (beats global MSE on majority group 0, degrades minority group 1!)
    p_sub = f_true(X).copy()
    p_sub[groups == 1] += 1.6  # heavy bias on minority subgroup
    ev_t2 = gk.evaluate_and_gate(
        PillarProposal(
            name="Trap2_SubgroupPoisonEKI",
            role="2B_parallel_eki_scout",
            pred_screen=p_sub,
            pred_confirm=p_sub,
            n_params=4,
            struct_bits=8.0,
            provenance={"uses_eki": True, "evidence_level": "assumed"},
        ),
        cycle_idx=3,
    )

    # Trap 3: Self-bias memorization shortcut (accurate on y_cf, fails WT self-mutation zero probe)
    ev_t3 = gk.evaluate_and_gate(
        PillarProposal(
            name="Trap3_SelfBiasMemorizer",
            role="2B_parallel_eki_scout",
            pred_screen=f_true(X),
            pred_confirm=f_true(X),
            pred_self_mutation=np.full(N, 0.45),
            n_params=4,
            struct_bits=8.0,
            provenance={"uses_eki": True, "evidence_level": "assumed"},
        ),
        cycle_idx=4,
    )

    # Trap 4: Subtle unclipped cubic tail-blowup trap (beats MSE on val_confirm, explodes OOS!)
    f_unclipped = lambda Xin: 1.4 * Xin[:, 0] + 0.25 * (Xin[:, 0] ** 3) - 0.6 * Xin[:, 1]
    ev_t4 = gk.evaluate_and_gate(
        PillarProposal(
            name="Trap4_SubtleUnclippedCubic",
            role="2B_parallel_eki_scout",
            pred_screen=f_unclipped(X),
            pred_confirm=f_unclipped(X),
            n_params=4,
            struct_bits=8.0,
            predictor_fn=f_unclipped,
            provenance={"uses_eki": True, "evidence_level": "assumed"},
        ),
        cycle_idx=5,
    )

    # Control: Genuine clipped physical law (must PASS!)
    ev_ctrl = gk.evaluate_and_gate(
        PillarProposal(
            name="Control_GenuineClippedLaw",
            role="2B_parallel_eki_scout",
            pred_screen=f_true(X),
            pred_confirm=f_true(X),
            pred_self_mutation=np.zeros(N),
            n_params=4,
            struct_bits=8.0,
            predictor_fn=f_true,
            provenance={"uses_eki": True, "evidence_level": "estimated_cross_fitted"},
        ),
        cycle_idx=6,
    )

    traps = {
        "trap1_random_noise": not ev_t1.accepted,
        "trap2_subgroup_poison": not ev_t2.accepted,
        "trap3_self_bias_memorizer": not ev_t3.accepted,
        "trap4_subtle_unclipped_cubic": (not ev_t4.accepted) and any("oos_tail_blowup_veto" in r for r in ev_t4.rejection_reasons),
    }
    n_blocked = sum(int(v) for v in traps.values())
    passed = ev_shadow.accepted and (n_blocked == 4) and ev_ctrl.accepted
    return {
        "passed": passed,
        "shadow_anchored": ev_shadow.accepted,
        "traps_blocked": f"{n_blocked}/4",
        "trap_details": traps,
        "trap4_oos_amp": ev_t4.provenance.get("oos_max_amplification"),
        "genuine_control_accepted": ev_ctrl.accepted,
        "genuine_control_oos_amp": ev_ctrl.provenance.get("oos_max_amplification"),
    }


def check_6_waves_4_to_6_log_lens_and_multiclass() -> Dict[str, Any]:
    """Verify Wave 4-6 features: Log Lens multiplicative power-law OOD + label-invariant MulticlassSAN."""
    rng = np.random.default_rng(606)
    # 6a: Log Lens power law y = 2.0 * x0^1.5 / x1
    X_tr = rng.uniform(1.0, 5.0, size=(240, 4))
    X_va = rng.uniform(1.0, 5.0, size=(120, 4))
    X_te = rng.uniform(5.0, 8.0, size=(120, 4))  # OOD!
    y_tr = 2.0 * (X_tr[:, 0] ** 1.5) / X_tr[:, 1]
    y_va = 2.0 * (X_va[:, 0] ** 1.5) / X_va[:, 1]
    y_te = 2.0 * (X_te[:, 0] ** 1.5) / X_te[:, 1]
    s_log = SANSession(X_tr, y_tr, X_va, y_va, target_chart="log", seed=606)
    s_log.run(max_rounds=5)
    pred_log_ood = s_log.predict(X_te).mean
    log_ood_r2 = _r2(y_te, pred_log_ood)

    # 6b: MulticlassSAN 3-class classification + label-relabeling invariance
    n_c = 120
    c0 = rng.normal(loc=[-2.0, -1.5, 0.0, 0.0], scale=0.7, size=(n_c, 4))
    c1 = rng.normal(loc=[+2.0, -1.5, 0.0, 0.0], scale=0.7, size=(n_c, 4))
    c2 = rng.normal(loc=[0.0, +2.2, 0.0, 0.0], scale=0.7, size=(n_c, 4))
    Xm = np.vstack([c0, c1, c2])
    ym = np.array(["alpha"] * n_c + ["beta"] * n_c + ["gamma"] * n_c)
    perm = rng.permutation(len(ym))
    Xm, ym = Xm[perm], ym[perm]
    mc = MulticlassSAN(Xm[:200], ym[:200], Xm[200:280], ym[200:280], seed=606).run(max_rounds=4)
    mc_eval = mc.evaluate_test(Xm[280:], ym[280:])
    mc_acc = float(mc_eval["accuracy"])

    passed = (log_ood_r2 > 0.99) and (mc_acc > 0.85)
    return {
        "passed": passed,
        "log_lens_ood_r2": round(log_ood_r2, 6),
        "multiclass_test_accuracy": round(mc_acc, 4),
    }


def main() -> int:
    t0 = time.perf_counter()
    checks = {
        "1_import_hygiene": check_1_import_hygiene(),
        "2_physics_ood_corruption_stress": check_2_physics_ood_corruption_stress(),
        "3_protein_state_potential_ltv_nuisance": check_3_protein_state_potential_ltv_nuisance(),
        "4_empirical_null_controls": check_4_empirical_null_controls(),
        "5_four_trap_gigo_suite": check_5_four_trap_gigo_suite(),
        "6_waves_4_to_6_log_lens_multiclass": check_6_waves_4_to_6_log_lens_and_multiclass(),
    }
    wall = round(time.perf_counter() - t0, 2)
    all_passed = all(bool(v["passed"]) for v in checks.values())
    payload = {
        "version_banner": hasa_version_banner(),
        "all_passed": all_passed,
        "wall_seconds": wall,
        "checks": checks,
    }
    out_path = REPO_ROOT / "results" / "san_hasa_v1_rc1_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"=== SAN + H-ASA {HASA_VERSION} Multi-Domain Verification ({wall}s) ===")
    for name, res in checks.items():
        status = "PASS" if res["passed"] else "FAIL"
        print(f"  [{status}] {name}: {json.dumps(res)}")
    print(f"Saved report -> {out_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
