"""Tests for `ReasoningHelperAdviser`, `MaturityPolicy`, and end-to-end `SANSession` integration."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import numpy as np

from san.advisers import (
    Adviser,
    AdviserBudget,
    CompositeAdviser,
    FAILURE_MODE_CATALOG,
    MaturityPolicy,
    ReasoningHelperAdviser,
    assess_maturity_policy,
    load_reasoning_helper_docs,
    validate_advice_safety,
)
from san.session import SANSession, SessionBudget
from san.visionary import AdviceDeviationAdviser, VisionaryAdviser

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_maturity_policy_three_phases():
    """Verify 2D (stall_streak, residual_headroom) maturity policy keeps bootstrap & noise-floor
    light while activating backtracking-first + residual visionary escape when stalled with headroom."""
    # Phase 1: Early bootstrap, progressing cleanly -> both OFF, light lazy_on_stall
    p1 = assess_maturity_policy(stall_streak=0, val_r2=0.25, n_active=1)
    assert p1.phase == "bootstrap"
    assert p1.backtrack_recommended is False and p1.visionary_recommended is False
    assert p1.deviation_mode == "lazy_on_stall"

    # Phase 2a: Developed, stalled 1 round WITH residual headroom -> backtrack first!
    p2a = assess_maturity_policy(stall_streak=1, val_r2=0.72, n_active=4)
    assert p2a.phase == "developed_stalled_with_headroom"
    assert p2a.backtrack_recommended is True
    assert p2a.visionary_recommended is False
    assert p2a.residual_only_visionary is True

    # Phase 2b: Developed, stalled >= 2 rounds WITH residual headroom -> backtrack + residual visionary ON!
    p2b = assess_maturity_policy(stall_streak=2, val_r2=0.72, n_active=4)
    assert p2b.phase == "developed_stalled_with_headroom"
    assert p2b.backtrack_recommended is True and p2b.visionary_recommended is True
    assert p2b.residual_only_visionary is True
    assert p2b.deviation_mode == "audit"

    # Phase 3: Very developed & AT noise floor -> F42 anti-tampering turns visionary & backtrack OFF!
    p3 = assess_maturity_policy(stall_streak=3, val_r2=0.98, n_active=6)
    assert p3.phase == "saturated_noise_floor"
    assert p3.backtrack_recommended is False and p3.visionary_recommended is False


def test_reasoning_helper_adviser_failure_modes_and_light_default():
    """Verify light default (0 calls on healthy session) + concrete triggers for F34/F41, F06,
    F42 rollback & noise-floor, F11/F03 screen-confirm gap, F45 tail blindness, F47 ~50/50 queries,
    and F31 echo chamber — all passing `validate_advice_safety`."""
    adv = ReasoningHelperAdviser()
    assert isinstance(adv, Adviser)
    assert {"F03", "F06", "F11", "F31", "F34", "F41", "F42", "F43", "F45", "F47"}.issubset(FAILURE_MODE_CATALOG)

    budget = AdviserBudget(max_calls=20)

    # 1. Healthy progressing session -> returns None, spends 0 calls!
    res_ok = adv.advise({"n_features": 8, "stall_streak": 0, "val_r2": 0.55}, [], budget)
    assert res_ok is None and budget.calls_used == 0

    # 2. Stalled at narrow OFAT wedge (interaction_order=1) + correlated pair -> F34/F41 + F06
    ctx_wedge = {
        "n_features": 8,
        "stall_streak": 2,
        "val_r2": 0.50,
        "strategy": {"interaction_order": 1, "warp": 0},
        "correlated_pairs": [{"i": 2, "j": 5, "corr": 0.91}],
        "active_feature_ids": ["linear_0"],
        "rejected_feature_ids": [],
    }
    a_wedge = adv.advise(ctx_wedge, [], budget)
    assert a_wedge is not None
    ok, msg = validate_advice_safety(a_wedge, n_features=8)
    assert ok, msg
    fms = set(a_wedge.metadata["audit"]["triggered_failure_modes"])
    assert {"F34", "F41", "F06", "F43"}.issubset(fms)
    assert a_wedge.metadata["audit"]["f43_wall_class"] == "structural_wall"
    act_types = {a.action_type for a in a_wedge.actions}
    assert "update_strategy" in act_types and "propose_feature" in act_types

    # 3. F42 validation degradation -> recommends rollback to last validated checkpoint
    a_rb = adv.advise(
        {
            "n_features": 8,
            "stall_streak": 1,
            "val_r2": 0.80,
            "last_val_delta_bits": -3.5,
            "last_validated_checkpoint_id": "ckpt_round_2",
        },
        [],
        budget,
    )
    assert a_rb is not None and a_rb.category == "pause_or_rollback"
    assert a_rb.actions[0].action_type == "rollback"
    assert a_rb.actions[0].params["checkpoint_id"] == "ckpt_round_2"
    assert validate_advice_safety(a_rb, n_features=8)[0]

    # 4. F11/F03 screen-vs-confirm overfitting gap + F45 high aggregate R^2 hiding tail failures
    a_ver = adv.advise(
        {
            "n_features": 8,
            "stall_streak": 1,
            "val_r2": 0.88,
            "catastrophic_rate": 0.12,
            "screen_confirm_gap_bits": 7.5,
        },
        [],
        budget,
    )
    assert a_ver is not None
    fms_v = set(a_ver.metadata["audit"]["triggered_failure_modes"])
    assert {"F11", "F03", "F45"}.issubset(fms_v)
    assert a_ver.metadata["audit"]["layer_priority"] == "higher_avoid_fp"
    assert any(a.action_type == "update_strategy" and a.params.get("gate_mode") == "kraft" for a in a_ver.actions)
    assert validate_advice_safety(a_ver, n_features=8)[0]

    # 5. F47 maximum Shannon entropy (~50/50) active query selection (rejects saturated p=0.99 / p=0.01)
    a_f47 = adv.advise(
        {
            "n_features": 8,
            "stall_streak": 1,
            "val_r2": 0.60,
            "strategy": {"interaction_order": 2},
            "pool_probs": [0.99, 0.51, 0.01, 0.48, 0.98, 0.50],
        },
        [],
        budget,
    )
    assert a_f47 is not None
    obs_acts = [a for a in a_f47.actions if a.action_type == "suggest_observations"]
    assert len(obs_acts) == 1
    chosen_idxs = obs_acts[0].params["pool_indices"]
    assert set(chosen_idxs) == {1, 3, 5}, f"F47 should pick ~50/50 items {{1,3,5}}, got {chosen_idxs}"
    assert a_f47.metadata["audit"]["f43_wall_class"] == "information_wall"
    assert validate_advice_safety(a_f47, n_features=8)[0]

    # 6. F31 echoed adviser / high slop_rate triggers anti-echo diagnostic
    a_f31 = adv.advise(
        {"n_features": 8, "stall_streak": 0, "val_r2": 0.60, "adviser_slop_rate": 0.65},
        [],
        budget,
    )
    assert a_f31 is not None and "F31" in a_f31.metadata["audit"]["triggered_failure_modes"]
    assert validate_advice_safety(a_f31, n_features=8)[0]


def test_reasoning_helper_optional_docs_and_sansession_composition():
    """Verify optional sibling doc loading (zero crash when disabled), zero-torch isolation,
    and end-to-end composition inside `SANSession` alongside `VisionaryAdviser`."""
    # Disabled sibling checkout returns {} cleanly without error
    assert load_reasoning_helper_docs(allow_sibling_checkout=False) == {}

    # Zero-torch isolation check
    proc = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; from san.advisers import ReasoningHelperAdviser; "
            "assert 'torch' not in sys.modules; print('OK')",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout

    # End-to-end composition inside a real SANSession with CompositeAdviser!
    rng = np.random.default_rng(2026)
    N, d = 320, 8
    X = rng.standard_normal((N, d))
    y = 2.0 * X[:, 0] + 2.5 * (X[:, 2] * X[:, 3]) + 0.25 * rng.standard_normal(N)

    rh = ReasoningHelperAdviser()
    vis = AdviceDeviationAdviser(VisionaryAdviser(only_on_stall=True, seed=5), deviation_mode="lazy_on_stall", seed=5)
    comp = CompositeAdviser([rh, vis], name="rh_plus_visionary")

    sess = SANSession(
        X[:180], y[:180], X[180:260], y[180:260],
        adviser=comp,
        budget=SessionBudget(max_rounds=4, adviser_budget=AdviserBudget(max_calls=10)),
        seed=2026,
    )
    reports = sess.run(max_rounds=3)
    assert len(reports) >= 1
    assert sess.evaluate_test(X[260:], y[260:])["r2"] > 0.65


def test_heavy_tail_auto_advice_and_hasa_fixes():
    """Verify:
      1. `detect_heavy_tails` + `ReasoningHelperAdviser` auto-detects heavy tails (F44) and
         emits heavy-tail strategy advice, while staying silent on clean Gaussian data;
      2. Default bounded odd monotone link in `FormulationSpecialist.reformulate` never blows up OOD;
      3. Cluster-disjoint CV (`ParetoParentConsolidator`) + within-group decoys (`MatchedDecoyRepresentationSpecialist`);
      4. `fit_convex_or_contrast_fusion` heavy-tail + cluster-centered Huber-IRLS and
         `Tier0Gatekeeper` `max_q99_degradation` veto & `student_t_nu` code length."""
    from san.advisers import detect_heavy_tails
    from san.hasa.gates import Tier0Gatekeeper, fit_convex_or_contrast_fusion
    from san.hasa.orchestrator import ExternalEKIPillar
    from san.hasa.specialists import (
        FormulationSpecialist,
        MatchedDecoyRepresentationSpecialist,
        ParetoParentConsolidator,
    )
    from san.hasa.types import MissionSpec, PillarProposal

    rng = np.random.default_rng(20261)

    # 1. Clean Gaussian vs heavy-tailed (Z = -10.74) automatic F44 detection
    X_clean = rng.standard_normal((300, 6))
    assert detect_heavy_tails(X_clean)["heavy_tail"] is False
    rh = ReasoningHelperAdviser()
    b = AdviserBudget(max_calls=10)
    assert rh.advise({"n_features": 6, "stall_streak": 0, "X_train": X_clean}, [], b) is None

    X_ht = X_clean.copy()
    X_ht[:4, 0] = -10.74
    ht_info = detect_heavy_tails(X_ht)
    assert ht_info["heavy_tail"] is True and ht_info["max_abs_z_rob"] > 8.0
    adv_ht = rh.advise({"n_features": 6, "stall_streak": 0, "X_train": X_ht}, [], b)
    assert adv_ht is not None and "F44" in adv_ht.metadata["audit"]["triggered_failure_modes"]
    assert validate_advice_safety(adv_ht, n_features=6)[0]
    upd = [a for a in adv_ht.actions if a.action_type == "update_strategy"]
    assert len(upd) >= 1 and upd[0].params["tail_damp_mad"] == 4.0 and upd[0].params["student_t_nu"] == 5.0

    # 2. FormulationSpecialist default bounded odd link: monotone & zero OOD blowup on Z = -10.74!
    N_sc, N_cf = 240, 120
    p_sc = rng.standard_normal(N_sc)
    y_sc = 1.2 * np.tanh(0.8 * p_sc) + 0.15 * rng.standard_normal(N_sc)
    p_cf = rng.standard_normal(N_cf)
    p_cf[:3] = -10.74  # extreme OOD excursion!
    champ = PillarProposal(
        name="base", role="2A_symbolic_asa", pred_screen=p_sc, pred_confirm=p_cf,
        predictor_fn=lambda X: X[:, 0],
    )
    fb = FormulationSpecialist().reformulate(champ, p_sc[:, None], y_sc, p_cf[:, None], cycle_idx=1)
    link_prop = [p for p in fb.proposals if "LinkRecal" in p.name][0]
    assert link_prop.provenance["source"] == "formulation_bounded_odd_link"
    assert float(np.max(np.abs(link_prop.pred_confirm))) < 15.0  # old pn^3 exploded to > 1000!

    # 3. Cluster-centered Huber-IRLS + asinh tail damping beats raw contrast_ridge on shifted clusters + heavy tails
    groups = np.repeat(np.arange(6), 40)
    clu_shift = np.array([-0.8, -0.5, -0.2, 0.0, 0.1, -0.4])[groups]
    p0_s = clu_shift + 0.7 * rng.standard_normal(240)
    p1_s = clu_shift + 0.7 * rng.standard_normal(240)
    p1_s[:4] = -12.0  # extreme pillar glitch
    y_s = clu_shift + 0.6 * (p0_s - clu_shift) + 0.4 * (np.clip(p1_s, -3, 3) - clu_shift) + 0.2 * rng.standard_normal(240)
    # Test confirm split has zero cluster shift (shifted relative to val_screen mean!)
    p0_c = 0.7 * rng.standard_normal(160)
    p1_c = 0.7 * rng.standard_normal(160)
    p1_c[:3] = -12.0
    y_c = 0.6 * p0_c + 0.4 * np.clip(p1_c, -3, 3) + 0.2 * rng.standard_normal(160)

    _, pc_raw, _, _ = fit_convex_or_contrast_fusion(y_s, [p0_s, p1_s], [p0_c, p1_c], mode="contrast_ridge")
    _, pc_rob, _, _ = fit_convex_or_contrast_fusion(
        y_s, [p0_s, p1_s], [p0_c, p1_c], mode="contrast_ridge",
        tail_damp_mad=4.0, groups_screen=groups, robust_delta=1.5,
    )
    assert float(np.mean((y_c - pc_rob) ** 2)) < float(np.mean((y_c - pc_raw) ** 2))
    assert float(np.quantile(np.abs(y_c - pc_rob), 0.99)) < float(np.quantile(np.abs(y_c - pc_raw), 0.99))

    # 4. Within-group decoy probe + group-disjoint consolidator CV
    sig_true = rng.standard_normal(240)
    resid_s = 1.5 * sig_true + 0.2 * rng.standard_normal(240)
    pil_good = ExternalEKIPillar(name="good_src", predictor_fn=lambda X: X[:, 0])
    pil_clu_only = ExternalEKIPillar(name="clu_shortcut", predictor_fn=lambda X: clu_shift)
    spec_decoy = MatchedDecoyRepresentationSpecialist([pil_good, pil_clu_only], n_decoys=12, seed=7)
    fb_d = spec_decoy.probe_catalogue(
        np.column_stack([sig_true, clu_shift]), resid_s + clu_shift,
        cycle_idx=1, groups_screen=groups, robust_rank=True,
    )
    res_map = {r.source_name: r for r in fb_d.probe_results}
    assert res_map["good_src"].passed_decoy is True

    # 5. Tier0Gatekeeper: max_q99_degradation tail veto & Student-t MDL
    mission_ht = MissionSpec(
        mission_name="ht_test", objective="test tail veto",
        max_q99_degradation=0.10, student_t_nu=5.0, max_overfit_flags=None,
    )
    y_t = rng.standard_normal(200) * 0.5
    gk = Tier0Gatekeeper(mission_ht, y_t, y_screen=y_t)
    # Candidate improves MSE on 98% of points but explodes 2% tail -> MUST be vetoed by max_q99_degradation!
    p_tail_bad = 0.8 * y_t
    p_tail_bad[:4] = 8.0
    ev_bad = gk.evaluate_and_gate(
        PillarProposal(name="tail_bomb", role="2B_parallel_eki_scout", pred_screen=p_tail_bad, pred_confirm=p_tail_bad),
        cycle_idx=1,
    )
    assert ev_bad.accepted is False
    assert any("tail_q99_veto" in r for r in ev_bad.rejection_reasons)

    # Consolidator group-disjoint CV runs cleanly
    p_a = PillarProposal(name="pA", role="2A_symbolic_asa", pred_screen=p0_s, pred_confirm=0.7 * y_t[:160])
    p_b = PillarProposal(name="pB", role="2B_parallel_eki_scout", pred_screen=p1_s, pred_confirm=0.6 * y_t[:160])
    gk2 = Tier0Gatekeeper(MissionSpec(mission_name="c", objective="c", max_overfit_flags=None), y_t[:160], y_screen=y_s)
    evals_c, port = ParetoParentConsolidator().consolidate_and_ablate(
        [p_a, p_b], y_s, gk2, cycle_idx=1, groups_screen=groups,
    )
    assert isinstance(port.pruned_by_loo, list) and len(evals_c) >= 1


def test_f46_f33_background_hypersphere_adviser_and_preconditioner():
    """Verify F46 & F33 end-to-end:
      1. `detect_background_hypersphere` triggers F46/F33 on rank-3 signal in R^256 noise shell,
         stays silent on low-d clean inputs, and rejects pure noise in R^256 (`pure_noise_bulk=True`);
      2. `ReasoningHelperAdviser` auto-emits safe F46 `update_strategy` advice;
      3. `F46RawBackgroundShellPreconditioner` (fit strictly on X_train) rescues nonlinear RBF
         pairwise energy at d=256 (R^2 > 0.80 vs naive < 0.10) while acting as exact identity on clean low-d."""
    from san.advisers import detect_background_hypersphere
    from san.hasa import F46RawBackgroundShellPreconditioner

    rng = np.random.default_rng(202646)

    # 1. Low-d clean input -> silent, preconditioner is exact identity!
    X_low = rng.standard_normal((120, 8))
    d_low = detect_background_hypersphere(X_low)
    assert d_low["f46_triggered"] is False and d_low["f33_triggered"] is False
    pre_low = F46RawBackgroundShellPreconditioner(auto_gate=True).fit(X_low)
    assert pre_low.is_active is False
    assert np.array_equal(pre_low.transform(X_low), X_low)

    # 2. Pure noise in R^256 -> F03 matched-noise safety (0 false positives!)
    X_null = rng.normal(scale=0.25, size=(100, 256))
    d_null = detect_background_hypersphere(X_null)
    assert d_null["f46_triggered"] is False and d_null["est_rank"] == 0 and d_null["pure_noise_bulk"] is True
    rh = ReasoningHelperAdviser()
    b = AdviserBudget(max_calls=10)
    assert rh.advise({"n_features": 256, "stall_streak": 0, "X_train": X_null}, [], b) is None

    # 3. Rank-3 tetrahedral physical manifold inside R^256 isotropic noise shell (2*d*sigma^2 = 32.0!)
    N, d = 120, 256
    Q, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    centers = np.array([[1.6, 1.6, 1.6], [1.6, -1.6, -1.6], [-1.6, 1.6, -1.6], [-1.6, -1.6, 1.6]])
    Z = centers[rng.integers(0, 4, size=N)] + rng.normal(scale=0.55, size=(N, 3))
    Z -= np.mean(Z, axis=0, keepdims=True)
    S_true = Z @ Q.T
    X_obs = S_true + rng.normal(scale=0.25, size=(N, d))

    X_tr, X_te = X_obs[:80], X_obs[80:]
    S_tr, S_te = S_true[:80], S_true[80:]

    # Adviser auto-triggers F46 + F33 cleanly
    adv_f46 = rh.advise({"n_features": d, "stall_streak": 0, "X_train": X_tr}, [], b)
    assert adv_f46 is not None
    fms = set(adv_f46.metadata["audit"]["triggered_failure_modes"])
    assert {"F46", "F33"}.issubset(fms)
    assert validate_advice_safety(adv_f46, n_features=d)[0]
    assert any(a.action_type == "update_strategy" and a.params.get("f46_raw_shell_subtract") is True for a in adv_f46.actions)

    # Fit preconditioner strictly on X_tr (zero test leakage!) and test nonlinear RBF energy on X_te
    pre = F46RawBackgroundShellPreconditioner(auto_gate=True).fit(X_tr)
    assert pre.is_active is True and pre.diagnostics["est_rank"] == 3

    def _sq_dists(M: np.ndarray) -> np.ndarray:
        sq = np.sum(M ** 2, axis=1)
        return np.maximum(sq[:, None] + sq[None, :] - 2.0 * (M @ M.T), 0.0)

    tau = 2.0
    u_tr, v_tr = np.triu_indices(len(X_tr), k=1)
    u_te, v_te = np.triu_indices(len(X_te), k=1)
    y_tr = 3.5 * np.exp(-_sq_dists(S_tr)[u_tr, v_tr] / tau) + rng.normal(scale=0.05, size=len(u_tr))
    y_te = 3.5 * np.exp(-_sq_dists(S_te)[u_te, v_te] / tau)

    def _rbf_r2(D2_tr_m: np.ndarray, D2_te_m: np.ndarray) -> float:
        r_tr = np.exp(-D2_tr_m[u_tr, v_tr] / tau)
        r_te = np.exp(-D2_te_m[u_te, v_te] / tau)
        Phi_tr = np.column_stack([np.ones_like(r_tr), r_tr])
        Phi_te = np.column_stack([np.ones_like(r_te), r_te])
        w = np.linalg.solve(Phi_tr.T @ Phi_tr + 1e-6 * np.eye(2), Phi_tr.T @ y_tr)
        pred = Phi_te @ w
        return float(1.0 - np.sum((pred - y_te) ** 2) / (np.sum((y_te - np.mean(y_te)) ** 2) + 1e-12))

    r2_naive = _rbf_r2(_sq_dists(X_tr), _sq_dists(X_te))
    r2_f46 = _rbf_r2(pre.debiased_pairwise_sq_dists(X_tr), pre.debiased_pairwise_sq_dists(X_te))
    assert r2_naive < 0.15
    assert r2_f46 > 0.80


def test_f06_carved_pocket_specialist_and_orchestrator_end_to_end():
    """Verify F06+F34+F45 localized rare-pocket discovery inside `HASAOrchestrator`:
      1. Recovers exact localized zero-marginal Mechanism C (+3.6*x1*x2 inside B_rare in dims (6,7))
         and passes Tier-0 untouched `val_confirm` Kraft MDL gate, slashing q99 > 4x;
      2. Stays completely silent (0 false accepts) on pure bulk Mechanism A (F03 null control);
      3. Preserves zero-torch import isolation for both `san.advisers` and `san.hasa`."""
    from san.advisers import detect_localized_rare_pocket
    from san.hasa import (
        F06CarvedPocketSpecialist,
        HASAOrchestrator,
        MissionSpec,
        PillarProposal,
        SymbolicASAWorker,
    )

    def _make_fog(n: int, seed: int, has_c: bool):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 8))
        X[:, 1] = rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.3, size=n)
        X[:, 2] = rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.3, size=n)
        X[:, 6:8] = rng.uniform(-2.5, 2.5, size=(n, 2))
        y = 1.8 * X[:, 0] - 1.0 * X[:, 3]
        in_rare = np.linalg.norm(X[:, 6:8] - np.array([[1.15, -1.05]]), axis=1) <= 0.92
        if has_c:
            y = y + np.where(in_rare, 3.6 * X[:, 1] * X[:, 2], 0.0)
        return X, y + rng.normal(scale=0.15, size=n), y, in_rare

    # 1. Hidden Mechanism C case
    Xtr, ytr, _, _ = _make_fog(900, 7070, True)
    Xsc, ysc, _, _ = _make_fog(450, 17070, True)
    Xcf, ycf, _, _ = _make_fog(450, 27070, True)
    Xte, _, yte_clean, in_rare_te = _make_fog(800, 37070, True)

    # Fit bulk linear anchor on Xtr
    Xa = np.column_stack([np.ones(len(Xtr)), Xtr[:, [0, 3]]])
    b_lin = np.linalg.lstsq(Xa, ytr, rcond=None)[0]
    bulk_fn = lambda Xm, b=b_lin: b[0] + b[1] * Xm[:, 0] + b[2] * Xm[:, 3]

    # Adviser detects localized pocket directly
    res_tr = ytr - bulk_fn(Xtr)
    pdiag = detect_localized_rare_pocket(Xtr, res_tr)
    assert pdiag["f06_rare_pocket"] is True and pdiag["loc_pair"] == [6, 7]
    rh = ReasoningHelperAdviser()
    adv = rh.advise({"n_features": 8, "stall_streak": 0, "X_train": Xtr, "residuals": res_tr}, [], AdviserBudget(max_calls=10))
    assert adv is not None and {"F06", "F45"}.issubset(set(adv.metadata["audit"]["triggered_failure_modes"]))
    assert validate_advice_safety(adv, n_features=8)[0]

    # Run inside HASAOrchestrator with Tier-0 Kraft MDL gating on untouched X_confirm
    class _StaticBulkWorker(SymbolicASAWorker):
        def __init__(self):
            pass

        def run(self, X_train, y_train, X_screen, y_screen, X_confirm, *, cycle_idx=1):
            return PillarProposal(
                name=f"Bulk_Linear_c{cycle_idx}",
                role="2A_symbolic_asa",
                pred_screen=bulk_fn(X_screen),
                pred_confirm=bulk_fn(X_confirm),
                n_params=3,
                struct_bits=8.0,
                predictor_fn=bulk_fn,
                adversary_rbb_r2=0.01,
            )

    mission = MissionSpec(mission_name="fog_f06", objective="recover hidden rare C", max_cycles=3, max_overfit_flags=None)
    orch = HASAOrchestrator(
        mission,
        X_train=Xtr, y_train=ytr,
        X_screen=Xsc, y_screen=ysc,
        X_confirm=Xcf, y_confirm=ycf,
        asa_worker=_StaticBulkWorker(),
        f06_pocket_specialist=F06CarvedPocketSpecialist(),
    )
    rep = orch.run()
    champ = orch.gatekeeper.champion_proposal
    assert champ is not None and "F06_CarvedPocket_pair_prod_1_2" in champ.name
    p_bulk_te = bulk_fn(Xte)
    p_f06_te = champ.predictor_fn(Xte)
    q99_bulk = float(np.percentile(np.abs(yte_clean - p_bulk_te), 99))
    q99_f06 = float(np.percentile(np.abs(yte_clean - p_f06_te), 99))
    assert q99_f06 < 0.25 * q99_bulk
    assert float(np.sqrt(np.mean((yte_clean[in_rare_te] - p_f06_te[in_rare_te]) ** 2))) < 0.25 * float(
        np.sqrt(np.mean((yte_clean[in_rare_te] - p_bulk_te[in_rare_te]) ** 2))
    )

    # 2. Pure bulk Mechanism A null control -> 0 false accepts!
    Xtr0, ytr0, _, _ = _make_fog(900, 9090, False)
    Xsc0, ysc0, _, _ = _make_fog(450, 19090, False)
    Xcf0, ycf0, _, _ = _make_fog(450, 29090, False)
    assert detect_localized_rare_pocket(Xtr0, ytr0 - bulk_fn(Xtr0))["f06_rare_pocket"] is False
    orch0 = HASAOrchestrator(
        mission,
        X_train=Xtr0, y_train=ytr0,
        X_screen=Xsc0, y_screen=ysc0,
        X_confirm=Xcf0, y_confirm=ycf0,
        asa_worker=_StaticBulkWorker(),
        f06_pocket_specialist=F06CarvedPocketSpecialist(),
    )
    orch0.run()
    assert orch0.gatekeeper.champion_proposal is not None
    assert "F06_CarvedPocket" not in orch0.gatekeeper.champion_proposal.name

    # 3. Zero-torch import isolation for both san.advisers and san.hasa
    proc = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; from san.advisers import detect_background_hypersphere, detect_localized_rare_pocket; "
            "from san.hasa import F46RawBackgroundShellPreconditioner, F06CarvedPocketSpecialist; "
            "assert 'torch' not in sys.modules; print('ZERO_TORCH_OK')",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_hasa_orchestrator_auto_f46_precondition_inference_and_vault_parity():
    """P0 regression test: when `auto_f46_precondition=True` activates on a high-dim background
    shell, `HASAOrchestrator.predict()`, `predict_crystal()`, `predict_composite()`,
    `predict_components()`, `evaluate_locked_vault()`, and unstarted `SymbolicASAWorker` MUST
    apply the train-fitted preconditioner exactly once (zero train/test feature-space mismatch)."""
    import inspect
    from san.hasa import HASAOrchestrator, MissionSpec, SymbolicASAWorker
    from san.session import SANSession, SessionBudget

    # Public __init__ must not expose private _gpu_probe_override hook
    sig_params = inspect.signature(HASAOrchestrator.__init__).parameters
    assert "_gpu_probe_override" not in sig_params

    rng = np.random.default_rng(2027)
    d = 48
    n_tr, n_sc, n_cf, n_te = 240, 120, 120, 160
    N = n_tr + n_sc + n_cf + n_te
    # Low-rank clean signal embedded in strong isotropic background shell (triggers F46!)
    U_sig = np.zeros((2, d), dtype=np.float64)
    U_sig[0, :6] = 1.0 / np.sqrt(6.0)
    U_sig[1, 6:12] = 1.0 / np.sqrt(6.0)
    Z_lat = rng.normal(0.0, 2.8, size=(N, 2))
    X_clean = Z_lat @ U_sig
    X_raw = X_clean + rng.normal(0.0, 1.0, size=(N, d))
    y = 2.5 * Z_lat[:, 0] - 1.8 * Z_lat[:, 1] + 0.15 * rng.normal(size=N)

    X_tr, y_tr = X_raw[:n_tr], y[:n_tr]
    X_sc, y_sc = X_raw[n_tr:n_tr + n_sc], y[n_tr:n_tr + n_sc]
    X_cf, y_cf = X_raw[n_tr + n_sc:n_tr + n_sc + n_cf], y[n_tr + n_sc:n_tr + n_sc + n_cf]
    X_te, y_te = X_raw[n_tr + n_sc + n_cf:], y[n_tr + n_sc + n_cf:]

    sess = SANSession(
        X_tr, y_tr, X_sc, y_sc,
        budget=SessionBudget(max_rounds=5),
        seed=17,
    )
    orch = HASAOrchestrator(
        MissionSpec(mission_name="f46_parity", objective="verify f46 inference parity", max_cycles=2, max_overfit_flags=None),
        X_train=X_tr, y_train=y_tr,
        X_screen=X_sc, y_screen=y_sc,
        X_confirm=X_cf, y_confirm=y_cf,
        asa_worker=SymbolicASAWorker(sess, rounds_per_dispatch=3),
        auto_f46_precondition=True,
        neural_residue_mode="off",
    )
    assert orch.f46_preconditioner is not None and orch.f46_preconditioner.is_active is True
    # Unstarted inner SANSession must have been aligned to the exact preconditioned X_train
    assert np.allclose(sess.X_train, orch.X_train, atol=1e-12)

    rep = orch.run()
    assert rep.champion_eval is not None and rep.champion_eval.confirm_r2 > 0.85

    # 1. Confirm-raw inference via predict() & evaluate_locked_vault() must match confirm_r2 EXACTLY
    cf_pred = orch.predict(X_cf).mean
    cf_r2 = 1.0 - float(np.mean((y_cf - cf_pred) ** 2)) / float(np.var(y_cf))
    assert abs(cf_r2 - float(rep.champion_eval.confirm_r2)) < 1e-10

    cf_vault = orch.evaluate_locked_vault("confirm_raw_check", X_cf, y_cf)
    assert abs(float(cf_vault["f45"]["r2"]) - float(rep.champion_eval.confirm_r2)) < 1e-10

    # 2. Held-out test_raw predictions across all predict* methods must apply pre.transform ONCE
    champ = orch.gatekeeper.champion_proposal
    assert champ is not None and champ.predictor_fn is not None
    expected_te = np.asarray(champ.predictor_fn(orch.f46_preconditioner.transform(X_te)), dtype=np.float64).ravel()
    assert np.allclose(orch.predict(X_te).mean, expected_te, atol=1e-10)
    assert np.allclose(orch.predict_crystal(X_te).mean, expected_te, atol=1e-10)
    assert np.allclose(orch.predict_composite(X_te).mean, expected_te, atol=1e-10)
    parts_te = orch.predict_components(X_te)
    assert np.allclose(parts_te["y_total"], expected_te, atol=1e-10)
    assert np.allclose(parts_te["y_crystal"], expected_te, atol=1e-10)

    # Verify raw-unpreconditioned predictions would have differed (proving test actually exercises preconditioning!)
    raw_wrong = np.asarray(champ.predictor_fn(X_te), dtype=np.float64).ravel()
    assert float(np.max(np.abs(expected_te - raw_wrong))) > 0.25

    te_vault = orch.evaluate_locked_vault("test_raw_vault", X_te, y_te)
    assert float(te_vault["f45"]["r2"]) > 0.85



