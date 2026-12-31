"""Comprehensive tests for `san.advisers`, `san.session`, and correctness review fixes."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest


def _make_hard_benchmark_data(seed: int = 42):
    """Generates a discriminating problem where autonomous 1st-order search stalls:
      y = 1.6 * (x0 + x1)/2 + 12.0 * (x0 - x1)/2 + 2.2 * xor3(2, 3, 4) + noise
    where (x0, x1) are correlated at r = 0.96 and xor3(2, 3, 4) has zero 1-way/2-way signal!
    """
    rng = np.random.default_rng(seed)
    n_tr, n_va, n_te, d = 320, 160, 160, 10
    n = n_tr + n_va + n_te
    r_target = 0.96
    var_eps = (1.0 - r_target) / (1.0 + r_target)
    z = rng.normal(0.0, 1.0, size=n)
    e = rng.normal(0.0, math.sqrt(var_eps), size=n)
    X = rng.normal(0.0, 1.0, size=(n, d))
    X[:, 0] = (z + e) / math.sqrt(1.0 + var_eps)
    X[:, 1] = (z - e) / math.sqrt(1.0 + var_eps)
    # Binary-sign coordinates for hidden 3-XOR on (2, 3, 4)
    for col in (2, 3, 4, 5, 6):
        X[:, col] = rng.choice([-1.0, 1.0], size=n)
    y = (
        1.6 * 0.5 * (X[:, 0] + X[:, 1])
        + 12.0 * 0.5 * (X[:, 0] - X[:, 1])
        + 2.2 * (X[:, 2] * X[:, 3] * X[:, 4])
        + rng.normal(0.0, 0.35, size=n)
    )
    return (
        X[:n_tr], y[:n_tr],
        X[n_tr : n_tr + n_va], y[n_tr : n_tr + n_va],
        X[n_tr + n_va :], y[n_tr + n_va :],
    )


def test_session_and_advisers_zero_heavy_dependencies():
    """Verify `san.advisers` and `san.session` stay pure stdlib + NumPy with zero heavy imports."""
    code = (
        "import sys, san, san.advisers, san.session; "
        "leaked = [m for m in ('torch', 'scipy', 'optuna', 'ortools', 'autoseed_graph') if m in sys.modules]; "
        "assert not leaked, f'leaked: {leaked}'; "
        "print('OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "OK" in out


def test_review_correctness_fixes_ville_itsa_and_binary_f45():
    """Verify fixes for the 5 correctness issues found during architecture review."""
    from san.eval import evaluate_predictor_f45
    from san.guards import UniversalVilleSwitch
    from san.itsa import DynamicReversibleITSA, HierarchicalTriPermissionITSA

    # 1. UniversalVilleSwitch first_crossing_step exactness + zero cross-alpha mutation
    sw = UniversalVilleSwitch(n_alts=2)
    sw.update_log2_lr([2.0, 2.0])   # step 1: 2.0 bits (crosses alpha=0.5 -> 1 bit)
    sw.update_log2_lr([4.5, 4.5])   # step 2: 6.5 bits (crosses alpha=0.02 -> 5.64 bits)
    sw.update_log2_lr([1.0, 1.0])   # step 3: 7.5 bits (peak is step 3, NOT first crossing!)
    assert sw.hard_ville_triggered(alpha=0.5) is True
    assert sw.first_crossing_step(alpha=0.5) == 1
    assert sw.first_crossing_step(alpha=0.02) == 2
    assert sw.first_crossing_step(alpha=1e-6) is None

    # 2. HierarchicalTriPermissionITSA verified default thresholds + pending_obs rollback parity
    class ZeroBase:
        def predict(self, X):
            return np.zeros(len(np.atleast_2d(X)), dtype=np.float64)

    hitsa = HierarchicalTriPermissionITSA(
        base_predictor=ZeroBase(), base_sigma=0.4, n_features=4, auto_revise_on_observe=False
    )
    assert hitsa.engine.tau_pred_bits == 12.0
    assert hitsa.engine.min_confirm_hits == 12
    assert hitsa.engine.tau_confirm_bits == 10.0

    hitsa.observe(np.ones(4), 1.0)
    snap_h = hitsa.checkpoint()
    hitsa.observe(np.ones(4), 2.0)
    assert len(hitsa._pending_obs) == 2
    hitsa.rollback(snap_h)
    assert len(hitsa._pending_obs) == 1

    ditsa = DynamicReversibleITSA(
        base_predictor=ZeroBase(), base_sigma=0.4, n_features=4, auto_revise_on_observe=False
    )
    ditsa.observe(np.ones(4), 1.0)
    snap_d = ditsa.checkpoint()
    ditsa.observe(np.ones(4), 2.0)
    ditsa.rollback(snap_d)
    assert len(ditsa._pending_obs) == 1

    # 3. evaluate_predictor_f45 rejects out-of-[0, 1] raw logits on binary tasks
    with pytest.raises(ValueError, match="probabilities in \\[0, 1\\]"):
        evaluate_predictor_f45(lambda X: np.array([-2.5, 3.2, -0.5, 1.8]), np.zeros((4, 2)), np.array([0, 1, 0, 1]))


def test_deterministic_save_load_pause_resume_continuation(tmp_path: Path):
    """Verify exact bit-for-bit continuation across pause -> JSON save -> load -> resume."""
    from san.advisers import AlgorithmicAdviser
    from san.session import SANSession, SessionBudget

    X_tr, y_tr, X_va, y_va, X_te, y_te = _make_hard_benchmark_data(seed=17)

    # Continuous 4-round session
    s_full = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=AlgorithmicAdviser(),
        budget=SessionBudget(max_rounds=6),
        seed=17,
    )
    for _ in range(4):
        s_full.step()

    # Split 2 rounds -> pause -> save -> load -> resume -> 2 rounds
    s_split = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=AlgorithmicAdviser(),
        budget=SessionBudget(max_rounds=6),
        seed=17,
    )
    s_split.step()
    s_split.step()
    s_split.pause("mid_run_check")
    assert s_split.status == "PAUSED"
    with pytest.raises(RuntimeError):
        s_split.step()

    save_path = tmp_path / "session_ckpt.json"
    s_split.save(save_path)
    # Verify pure JSON (human-inspectable, zero pickle)
    raw = json.loads(save_path.read_text(encoding="utf-8"))
    assert raw["state"]["status"] == "PAUSED"

    s_reloaded = SANSession.load(
        save_path, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
        adviser=AlgorithmicAdviser(),
    )
    s_reloaded.resume()
    s_reloaded.step()
    s_reloaded.step()

    assert [f.feature_id for f in s_full.active_features] == [f.feature_id for f in s_reloaded.active_features]
    assert np.allclose(s_full.predict(X_te).mean, s_reloaded.predict(X_te).mean, atol=1e-12)
    assert s_full.cumulative_candidates_tested == s_reloaded.cumulative_candidates_tested


def test_checkpoint_rollback_and_safety_code_injection_blocking():
    """Verify arbitrary code injection is blocked and rollback preserves failed intervention records."""
    from san.advisers import Advice, AdviceAction, LLMAdviser, MockLLMProvider, validate_advice_safety
    from san.session import SANSession, SessionBudget

    X_tr, y_tr, X_va, y_va, X_te, y_te = _make_hard_benchmark_data(seed=23)

    # 1. Safety validator blocks raw callables & code strings
    bad_adv = Advice(
        adviser_name="evil",
        adviser_kind="llm",
        category="invent_representation",
        actions=[AdviceAction(action_type="propose_feature", params={"kind": "linear", "indices": [0], "fn": lambda x: x})],
    )
    ok, msg = validate_advice_safety(bad_adv, n_features=10)
    assert ok is False and "callable" in msg

    # 2. MockLLMProvider(mode='code_inject') is hard-blocked inside SANSession and logged!
    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=LLMAdviser(MockLLMProvider(mode="code_inject")),
        budget=SessionBudget(max_rounds=4),
        seed=23,
    )
    ck0 = sess.checkpoint("before_r1")
    rep1 = sess.step()
    blocked = [iv for iv in sess.intervention_log if iv.decision == "safety_blocked"]
    assert len(blocked) == 1 and blocked[0].safety_passed is False

    # 3. Checkpoint & rollback restores exact model state while preserving audit log!
    sess.rollback(ck0)
    assert sess.round_idx == 0
    assert len(sess.active_features) == 0
    assert any(iv.decision == "rolled_back" for iv in sess.intervention_log)
    assert any(iv.decision == "safety_blocked" for iv in sess.intervention_log)


def test_misleading_advice_rejected_by_independent_gate():
    """Verify SAN's independent val_confirm Kraft gate rejects misleading LLM proposals."""
    from san.advisers import LLMAdviser, MockLLMProvider
    from san.session import SANSession, SessionBudget

    X_tr, y_tr, X_va, y_va, X_te, y_te = _make_hard_benchmark_data(seed=31)
    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=LLMAdviser(MockLLMProvider(mode="misleading")),
        budget=SessionBudget(max_rounds=4),
        seed=31,
    )
    sess.run(max_rounds=3)
    active_ids = {f.feature_id for f in sess.active_features}
    # Spurious high-index noise features (8, 9) MUST NOT be accepted!
    assert "pair_prod_8_9" not in active_ids
    assert "square_9" not in active_ids
    assert any(iv.decision == "rejected" for iv in sess.intervention_log)


def test_asynchronous_human_consultation_suspend_save_resume(tmp_path: Path):
    """Verify asynchronous HumanAdviser suspends session cleanly to JSON and resumes with human advice."""
    from san.advisers import Advice, AdviceAction, HumanAdviser
    from san.session import SANSession, SessionBudget

    X_tr, y_tr, X_va, y_va, X_te, y_te = _make_hard_benchmark_data(seed=55)
    ex_dir = tmp_path / "human_exchange"
    human = HumanAdviser(exchange_dir=ex_dir)

    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=human,
        budget=SessionBudget(max_rounds=4),
        seed=55,
    )
    rep_wait = sess.step()
    assert rep_wait.status == "AWAITING_HUMAN"
    assert sess.status == "AWAITING_HUMAN"
    assert sess.pending_human_question is not None
    q_id = sess.pending_human_question.question_id
    assert (ex_dir / f"question_{q_id}.json").is_file()

    # Persist suspended session to disk
    sess_file = tmp_path / "suspended_human_session.json"
    sess.save(sess_file)

    # Human asynchronously writes structured JSON response proposing corr_diff(0, 1)!
    resp_advice = Advice(
        adviser_name="human_expert",
        adviser_kind="human",
        category="propose_knowledge",
        question_id=q_id,
        rationale="Domain expert knows x0-x1 difference drives the response.",
        confidence=0.95,
        actions=[AdviceAction(action_type="propose_feature", params={"kind": "corr_diff", "indices": [0, 1]})],
    )
    (ex_dir / f"response_{q_id}.json").write_text(json.dumps(resp_advice.to_dict()), encoding="utf-8")

    # Reload suspended session, resume, and run step -> human proposal independently accepted!
    reloaded = SANSession.load(
        sess_file, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
        adviser=HumanAdviser(exchange_dir=ex_dir),
    )
    reloaded.resume()
    rep_resumed = reloaded.step()
    assert "corr_diff_0_1" in rep_resumed.accepted_feature_ids
    assert any(iv.adviser_kind == "human" and iv.decision == "accepted" for iv in reloaded.intervention_log)


def test_optuna_cpsat_composite_budget_caps_and_interop():
    """Verify Optuna ask/tell, CP-SAT combinatorial subsetting, financial caps, ask/tell, and SAN interop."""
    from san.advisers import (
        AdviserBudget,
        CPSATCombinatorialAdviser,
        CompositeAdviser,
        LLMAdviser,
        MockLLMProvider,
        OptunaStrategyAdviser,
    )
    from san.core import capabilities_of
    from san.eval import GamePredictorAdapter
    from san.itsa import DynamicReversibleITSA
    from san.session import SANSession, SessionBudget

    X_tr, y_tr, X_va, y_va, X_te, y_te = _make_hard_benchmark_data(seed=73)

    # 1. CP-SAT combinatorial adviser enforces disjoint indices & bit cap
    cp = CPSATCombinatorialAdviser(max_select=2, max_total_bits=18.0, disjoint_indices=True)
    chosen = cp.solve_subset([
        {"indices": [0, 1], "score": 5.0, "bits": 8.0},
        {"indices": [1, 2], "score": 4.5, "bits": 8.0},  # overlaps with [0, 1]
        {"indices": [3, 4], "score": 4.0, "bits": 8.0},  # disjoint!
    ])
    assert chosen == [0, 2]

    # 2. Financial budget cap blocks simulated paid LLM calls when max_cost_usd = $0.00!
    paid_mock = MockLLMProvider(mode="helpful", simulated_cost_per_call_usd=0.05)
    llm_paid = LLMAdviser(paid_mock, estimated_cost_per_call_usd=0.05)
    zero_budget = AdviserBudget(max_calls=5, max_cost_usd=0.0)
    assert llm_paid.advise({"round_idx": 1}, [], zero_budget) is None
    assert len(paid_mock.call_history) == 0

    # 3. CompositeAdviser (Optuna ask/tell + CP-SAT + MockLLM) improves test R2 & interoperates with SAN
    opt_adv = OptunaStrategyAdviser(seed=73)
    comp = CompositeAdviser([opt_adv, cp, LLMAdviser(MockLLMProvider(mode="helpful"))])
    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=comp,
        budget=SessionBudget(max_rounds=5, adviser_budget=AdviserBudget(max_calls=20, max_cost_usd=0.0)),
        seed=73,
    )
    # Test Optuna-style ask() with informative observation pool EIG
    ask_pkt = sess.ask(X_pool=X_te[:30])
    assert any(q["kind"] == "informative_observation" for q in ask_pkt["questions"])

    sess.run(max_rounds=4)
    te_metrics = sess.evaluate_test(X_te, y_te)
    assert te_metrics["r2"] > 0.80
    assert opt_adv._total_tells >= 1 or opt_adv.backend_used_ == "optuna"

    # Interoperability with san.core, GAME, and DynamicReversibleITSA
    caps = capabilities_of(sess)
    assert caps["predictor"] is True and caps["has_rules"] is True and caps["reversible"] is True
    assert GamePredictorAdapter(sess, name="san_session").verify_native_game_equivalence(X_te[:15])["equivalent"] is True
    itsa_wrapped = DynamicReversibleITSA(base_predictor=sess, base_sigma=0.4, n_features=X_te.shape[1])
    assert capabilities_of(itsa_wrapped)["online_learner"] is True


def test_mission1_permutation_equivariance_isolation_expenditure_and_rollback():
    """Mission 1 Regression Suite:
      1. Exact column-rotation / random-permutation equivariance (max R2 drift < 1e-10),
      2. Strict val_confirm isolation from inspect() / adviser context,
      3. Monotonic expenditure & Kraft evaluation step across rollback(),
      4. CompositeAdviser exact sub-call counting and budget cap enforcement.
    """
    from san.advisers import (
        Advice,
        AdviceAction,
        AdviserBudget,
        AlgorithmicAdviser,
        CPSATCombinatorialAdviser,
        CompositeAdviser,
        LLMAdviser,
        MockLLMProvider,
        OptunaStrategyAdviser,
    )
    from san.session import SANSession, SessionBudget

    X_tr, y_tr, X_va, y_va, X_te, y_te = _make_hard_benchmark_data(seed=101)
    d = X_tr.shape[1]

    # 1. Exact permutation equivariance under rotation + reversal + random permutation
    r2_by_perm = []
    for perm in [np.arange(d), np.roll(np.arange(d), 5), np.arange(d)[::-1].copy()]:
        b = SessionBudget(max_rounds=6, max_total_candidates=140, adviser_budget=AdviserBudget(max_calls=12, max_cost_usd=0.0))
        s = SANSession(
            X_tr[:, perm], y_tr, X_va[:, perm], y_va,
            adviser=LLMAdviser(MockLLMProvider(mode="helpful")),
            budget=b, seed=101,
        )
        # Verify strict val_confirm isolation in inspect() BEFORE and AFTER stepping
        ctx0 = s.inspect()
        assert "val_confirm_mdl_bits" not in ctx0["mdl_splits"]
        assert "val_confirm_rmse" not in ctx0["mdl_splits"]
        assert "val_all_mdl_bits" not in ctx0["mdl_splits"]
        s.run()
        r2_by_perm.append(s.evaluate_test(X_te[:, perm], y_te)["r2"])
    assert max(r2_by_perm) - min(r2_by_perm) < 1e-10
    assert min(r2_by_perm) > 0.95

    # 2. Monotone expenditure & Kraft eval counter across rollback() + clean advice-triggered rollback
    b_rb = SessionBudget(max_rounds=6, max_total_candidates=140, adviser_budget=AdviserBudget(max_calls=10, max_cost_usd=1.0))
    s_rb = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=LLMAdviser(MockLLMProvider(mode="helpful", simulated_cost_per_call_usd=0.02), estimated_cost_per_call_usd=0.02),
        budget=b_rb, seed=101,
    )
    ck0 = s_rb.checkpoint("start")
    s_rb.step()
    cands_after_1 = s_rb.cumulative_candidates_tested
    cost_after_1 = s_rb.budget.adviser_budget.cost_usd_used
    wall_after_1 = s_rb.budget.wall_used
    kstep_after_1 = s_rb._kraft_eval_step
    assert cands_after_1 > 0 and cost_after_1 >= 0.02 and kstep_after_1 == 1

    # Rollback via advice action inside step() -> must return cleanly and NEVER decrease expenditure!
    s_rb.submit_advice(Advice(
        adviser_name="ctrl", adviser_kind="human", category="pause_or_rollback",
        actions=[AdviceAction(action_type="rollback", params={"checkpoint_id": ck0})],
    ))
    rep_rb = s_rb.step()
    assert rep_rb.round_idx == 0 and len(s_rb.active_features) == 0
    assert s_rb.cumulative_candidates_tested >= cands_after_1
    assert s_rb.budget.adviser_budget.cost_usd_used >= cost_after_1
    assert s_rb.budget.wall_used >= wall_after_1
    assert s_rb._kraft_eval_step >= kstep_after_1

    # 3. CompositeAdviser exact sub-call counting and strict max_calls cap!
    comp = CompositeAdviser([
        OptunaStrategyAdviser(seed=101),
        CPSATCombinatorialAdviser(max_select=2),
        AlgorithmicAdviser(),
    ])
    b_cap = SessionBudget(max_rounds=2, adviser_budget=AdviserBudget(max_calls=2, max_cost_usd=0.0))
    s_cap = SANSession(X_tr, y_tr, X_va, y_va, adviser=comp, budget=b_cap, seed=101)
    s_cap.step()
    assert s_cap.budget.adviser_budget.calls_used == 2  # stopped cleanly at cap=2, NOT 3 or 1!


def test_val_groups_isolation_and_asymmetric_hinge_features(tmp_path):
    """Verify group-disjoint val_screen/val_confirm splitting (`val_groups`) and
    asymmetric `pos_part_prod` / `neg_part_prod` discovery + JSON save/load round-trip."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(314)
    X_tr = rng.normal(0.0, 1.0, size=(500, 6))
    X_va = rng.normal(0.0, 1.0, size=(240, 6))
    X_te = rng.normal(0.0, 1.0, size=(200, 6))
    X_tr[:, 1] = np.abs(X_tr[:, 1]) + 0.5  # positive burial-like coordinate
    X_va[:, 1] = np.abs(X_va[:, 1]) + 0.5
    X_te[:, 1] = np.abs(X_te[:, 1]) + 0.5
    # Asymmetric steric clash vs cavity signal: -1.8 * max(0, x0)*x1 - 0.9 * max(0, -x0)*x1
    def _fn(X):
        return -1.8 * np.maximum(0.0, X[:, 0]) * X[:, 1] - 0.9 * np.maximum(0.0, -X[:, 0]) * X[:, 1]

    y_tr = _fn(X_tr) + rng.normal(0.0, 0.25, size=len(X_tr))
    y_va = _fn(X_va) + rng.normal(0.0, 0.25, size=len(X_va))
    y_te = _fn(X_te) + rng.normal(0.0, 0.25, size=len(X_te))
    val_groups = np.repeat([f"cluster_{k}" for k in range(12)], 20)

    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        val_groups=val_groups,
        feature_names=["d_vol", "burial", "f2", "f3", "f4", "f5"],
        strategy={"interaction_order": 2, "enable_hinge_pairs": True, "pair_corr_floor": 0.08},
        budget=SessionBudget(max_rounds=5),
        seed=314,
    )
    # Strictly group-disjoint val_screen and val_confirm!
    g_sc = set(val_groups[sess._val_screen_idx].tolist())
    g_cf = set(val_groups[sess._val_confirm_idx].tolist())
    assert len(g_sc) >= 1 and len(g_cf) >= 1
    assert g_sc.isdisjoint(g_cf)

    sess.run()
    fids = {sp.feature_id for sp in sess.active_features}
    assert "pos_part_prod_0_1" in fids or "neg_part_prod_0_1" in fids
    r2_before = sess.evaluate_test(X_te, y_te)["r2"]
    assert r2_before > 0.90

    # Round-trip save/load preserves feature_names and exact predictions
    p = tmp_path / "hinge_grouped_session.json"
    sess.save(p)
    loaded = SANSession.load(p, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va)
    assert loaded.feature_names == ["d_vol", "burial", "f2", "f3", "f4", "f5"]
    assert abs(loaded.evaluate_test(X_te, y_te)["r2"] - r2_before) < 1e-12

    # Standardized catastrophic error resistance, memorization/fidelity, overfit detector & visionary wiring
    from san.eval import detect_overfitting_and_memorization

    f45 = loaded.evaluate_test(X_te, y_te)
    assert "cat_resistance" in f45 and abs(f45["cat_resistance"] - (1.0 - f45["cat_rate"])) < 1e-12
    assert "effect_std_ratio" in f45 and "response_slope" in f45 and "sign_inversion_rate" in f45
    assert f45["effect_std_ratio"] > 0.8 and f45["sign_inversion_rate"] < 0.10
    od_clean = detect_overfitting_and_memorization(y_te, loaded.predict(X_te).mean, cat_threshold=1.5)
    assert od_clean["n_flags"] == 0 and od_clean["verdict"] == "clean"
    od_sup = detect_overfitting_and_memorization(y_te, 0.15 * loaded.predict(X_te).mean, cat_threshold=1.5)
    assert "variant_effect_suppression" in od_sup["flags"]
    ctx = loaded.inspect()
    assert "stalled" in ctx and "active_feature_indices" in ctx and "last_advice_rejected" in ctx


def test_bug001_san_session_binary_01_targets_lifecycle_and_null_fwer(tmp_path):
    """Regression test for BUG-001: native binary {0, 1} targets in SANSession must not crash,
    must emit calibrated probabilities in (0, 1), persist across save/load, and keep 0 null FPs."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(701)
    X_tr = rng.normal(0.0, 1.0, size=(500, 8))
    X_va = rng.normal(0.0, 1.0, size=(240, 8))
    X_te = rng.normal(0.0, 1.0, size=(200, 8))

    def _bin_y(X):
        logits = 2.2 * X[:, 0] - 1.8 * X[:, 1]
        p = 1.0 / (1.0 + np.exp(-logits))
        return (rng.random(len(X)) < p).astype(np.float64)

    y_tr, y_va, y_te = _bin_y(X_tr), _bin_y(X_va), _bin_y(X_te)
    sess = SANSession(X_tr, y_tr, X_va, y_va, budget=SessionBudget(max_rounds=6), seed=701)
    assert sess._is_binary_target is True
    sess.run()

    pred = sess.predict(X_te)
    assert pred.probs is not None
    assert float(np.min(pred.probs)) > 0.0 and float(np.max(pred.probs)) < 1.0
    m = sess.evaluate_test(X_te, y_te)
    assert m["task"] == "binary" and m["auroc"] > 0.85

    p_file = tmp_path / "binary_session.json"
    sess.save(p_file)
    loaded = SANSession.load(p_file, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va)
    assert loaded._is_binary_target is True
    assert float(np.max(np.abs(loaded.predict(X_te).probs - pred.probs))) < 1e-12

    null_sess = SANSession(
        X_tr, rng.permutation(y_tr), X_va, rng.permutation(y_va),
        budget=SessionBudget(max_rounds=5), seed=702,
    )
    null_sess.run()
    assert len(null_sess.active_features) == 0


def test_bug002_autonomous_even_quadratic_and_abs_diff():
    """Regression test for BUG-002: SANSession autonomously discovers pure even quadratic laws
    (zero linear marginals, e.g. Ising / Galileo t^2) and relational `abs_diff` distances."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(703)
    X_tr = rng.uniform(-2.0, 2.0, size=(500, 6))
    X_va = rng.uniform(-2.0, 2.0, size=(240, 6))
    X_te = rng.uniform(-2.0, 2.0, size=(200, 6))

    fn_sq = lambda X: -1.5 * (X[:, 0] ** 2) - 1.0 * (X[:, 1] ** 2)
    s_sq = SANSession(
        X_tr, fn_sq(X_tr) + rng.normal(0, 0.1, len(X_tr)),
        X_va, fn_sq(X_va) + rng.normal(0, 0.1, len(X_va)),
        prior=None, strategy={"interaction_order": 2}, budget=SessionBudget(max_rounds=8), seed=703,
    )
    s_sq.run()
    fids_sq = {sp.feature_id for sp in s_sq.active_features}
    assert "square_0" in fids_sq and "square_1" in fids_sq
    assert s_sq.evaluate_test(X_te, fn_sq(X_te))["r2"] > 0.95

    fn_ad = lambda X: 2.0 * np.abs(X[:, 0] - X[:, 1])
    s_ad = SANSession(
        X_tr, fn_ad(X_tr) + rng.normal(0, 0.1, len(X_tr)),
        X_va, fn_ad(X_va) + rng.normal(0, 0.1, len(X_va)),
        prior=None, strategy={"interaction_order": 2}, budget=SessionBudget(max_rounds=8), seed=704,
    )
    s_ad.run()
    fids_ad = {sp.feature_id for sp in s_ad.active_features}
    assert "abs_diff_0_1" in fids_ad
    assert s_ad.evaluate_test(X_te, fn_ad(X_te))["r2"] > 0.95


def test_bug003_autonomous_abs_cusp_and_continuous_hinge_knee():
    """Regression test for BUG-003: SANSession autonomously discovers asymptotically linear
    cusps (`abs`) and continuous regime-break knees (`hinge_pos`) that extrapolate OOD."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(705)
    X_tr = rng.uniform(-2.0, 2.0, size=(500, 5))
    X_va = rng.uniform(-2.0, 2.0, size=(240, 5))
    X_ood = rng.uniform(-4.5, 4.5, size=(200, 5))

    fn_abs = lambda X: -2.0 * np.abs(X[:, 0])
    s_abs = SANSession(
        X_tr, fn_abs(X_tr) + rng.normal(0, 0.08, len(X_tr)),
        X_va, fn_abs(X_va) + rng.normal(0, 0.08, len(X_va)),
        prior=None, budget=SessionBudget(max_rounds=6), seed=705,
    )
    s_abs.run()
    assert "abs_0" in {sp.feature_id for sp in s_abs.active_features}
    assert s_abs.evaluate_test(X_ood, fn_abs(X_ood))["r2"] > 0.98

    fn_knee = lambda X: 0.5 * X[:, 0] + 0.5 * np.maximum(0.0, X[:, 0])
    s_kn = SANSession(
        X_tr, fn_knee(X_tr) + rng.normal(0, 0.05, len(X_tr)),
        X_va, fn_knee(X_va) + rng.normal(0, 0.05, len(X_va)),
        prior=None, budget=SessionBudget(max_rounds=6), seed=706,
    )
    s_kn.run()
    assert any(sp.kind in ("hinge_pos", "abs") for sp in s_kn.active_features)
    assert s_kn.evaluate_test(X_ood, fn_knee(X_ood))["r2"] > 0.97

    n_null_fp = 0
    for sd in range(10):
        sn = SANSession(
            X_tr, rng.normal(0, 1.0, len(X_tr)),
            X_va, rng.normal(0, 1.0, len(X_va)),
            prior=None, strategy={"interaction_order": 2}, budget=SessionBudget(max_rounds=5), seed=800 + sd,
        )
        sn.run()
        if len(sn.active_features) > 0:
            n_null_fp += 1
    assert n_null_fp <= 1


def test_feature_units_prevents_cross_unit_abs_diff_and_persists(tmp_path):
    """Verify optional `feature_units` blocks nonsensical cross-unit `abs_diff` while allowing
    same-unit physical differences (e.g. optical colors |g-r| or board file distances)."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(709)
    X_tr = rng.uniform(-2.0, 2.0, size=(500, 4))
    X_va = rng.uniform(-2.0, 2.0, size=(240, 4))
    X_te = rng.uniform(-2.0, 2.0, size=(200, 4))
    # True signal uses |x0 - x1| (same unit 'mag') + x2 (unit 'kpc')
    fn = lambda X: 2.0 * np.abs(X[:, 0] - X[:, 1]) + 1.2 * X[:, 2]
    units = ["mag", "mag", "kpc", "morph"]

    sess = SANSession(
        X_tr, fn(X_tr) + rng.normal(0, 0.08, len(X_tr)),
        X_va, fn(X_va) + rng.normal(0, 0.08, len(X_va)),
        feature_names=["g", "r", "R_kpc", "Hubble_T"],
        feature_units=units,
        strategy={"interaction_order": 2},
        budget=SessionBudget(max_rounds=6),
        seed=709,
    )
    sess.run()
    fids = {sp.feature_id for sp in sess.active_features}
    assert "abs_diff_0_1" in fids
    for sp in sess.active_features:
        if sp.kind == "abs_diff":
            assert units[sp.indices[0]] == units[sp.indices[1]]
    assert sess.evaluate_test(X_te, fn(X_te))["r2"] > 0.95

    p = tmp_path / "units_sess.json"
    sess.save(p)
    loaded = SANSession.load(p, X_train=X_tr, y_train=fn(X_tr), X_val=X_va, y_val=fn(X_va))
    assert loaded.feature_units == units


def test_automatic_log_lens_recovers_power_law_and_persists_with_zero_null_fp(tmp_path):
    """Automatic Jacobian-exact Log Lens recovers exact multiplicative power laws
    (like T_eq ~ T_star * sqrt(R_star / a)) in raw heterogeneous physical units,
    persists cleanly to JSON, and rejects skewed positive noise with 0 false discoveries."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(901)
    # Heterogeneous physical units spanning 5 orders of magnitude!
    def _sample(n, *, ood=False):
        teff = rng.uniform(6000.0, 9000.0, n) if ood else rng.uniform(3000.0, 6000.0, n)
        rad = rng.uniform(0.5, 2.5, n)
        a_au = rng.uniform(0.02, 2.0, n)
        d1 = rng.uniform(0.1, 10.0, n)
        X = np.column_stack([teff, rad, a_au, d1])
        y = 0.0005 * teff * np.sqrt(rad / a_au) * np.exp(rng.normal(0.0, 0.02, n))
        return X, y

    X_tr, y_tr = _sample(700)
    X_va, y_va = _sample(350)
    X_ood, y_ood = _sample(300, ood=True)

    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        feature_names=["T_eff", "R_star", "a_AU", "distr"],
        strategy={"interaction_order": 2, "enable_log_lens": True},
        budget=SessionBudget(max_rounds=10),
        seed=901,
    )
    sess.run()
    assert sess.target_chart == "log"
    assert sess.evaluate_test(X_ood, y_ood)["r2"] > 0.98

    # JSON save/load exact round-trip of target_chart='log'
    p = tmp_path / "log_lens.json"
    sess.save(p)
    loaded = SANSession.load(p, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va)
    assert loaded.target_chart == "log"
    np.testing.assert_allclose(sess.predict(X_ood).mean, loaded.predict(X_ood).mean, rtol=1e-9, atol=1e-9)

    # Skewed positive permuted null must NOT trigger false discoveries or spurious chart switch
    y_null_tr = rng.permutation(y_tr)
    y_null_va = rng.permutation(y_va)
    sn = SANSession(
        X_tr, y_null_tr, X_va, y_null_va,
        strategy={"interaction_order": 2, "enable_log_lens": True},
        budget=SessionBudget(max_rounds=6),
        seed=902,
    )
    sn.run()
    assert len(sn.active_features) == 0
    assert sn.target_chart == "raw"


def test_composition_recovers_chebyshev_max_and_respects_feature_units(tmp_path):
    """1-step composition discovers Chebyshev king distance max(|f1-f2|, |r1-r2|)
    autonomously, persists cleanly to JSON, and enforces feature_units compatibility."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(903)
    X_tr = rng.integers(0, 8, size=(800, 5)).astype(np.float64)
    X_va = rng.integers(0, 8, size=(400, 5)).astype(np.float64)
    X_te = rng.integers(0, 8, size=(300, 5)).astype(np.float64)
    fn = lambda X: np.maximum(np.abs(X[:, 0] - X[:, 2]), np.abs(X[:, 1] - X[:, 3]))
    units = ["board", "board", "board", "board", "other"]

    sess = SANSession(
        X_tr, fn(X_tr) + rng.normal(0.0, 0.05, len(X_tr)),
        X_va, fn(X_va) + rng.normal(0.0, 0.05, len(X_va)),
        feature_units=units,
        strategy={"interaction_order": 2, "enable_composition": True},
        budget=SessionBudget(max_rounds=10),
        seed=903,
    )
    sess.run()
    # Either max(a, b) directly or the exact algebraic identity a + b - min(a, b) == max(a, b)
    assert any(sp.kind == "compose" and sp.params.get("op") in ("max", "min") for sp in sess.active_features)
    assert sess.evaluate_test(X_te, fn(X_te))["r2"] > 0.99

    p = tmp_path / "compose_sess.json"
    sess.save(p)
    loaded = SANSession.load(p, X_train=X_tr, y_train=fn(X_tr), X_val=X_va, y_val=fn(X_va))
    np.testing.assert_allclose(sess.predict(X_te).mean, loaded.predict(X_te).mean, rtol=1e-9, atol=1e-9)


def test_periodic_and_composition_recover_bell_singlet_ood():
    """Periodic primitives + 1-step composition recover exact Bell-singlet interference
    E = -V * cos(phi_a - phi_b) and generalize to shifted 2*pi-periodic OOD angles."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(904)
    def _sample(n, *, ood=False):
        V = rng.uniform(0.3, 1.0, n)
        pa = rng.uniform(np.pi, 3.0 * np.pi, n) if ood else rng.uniform(-np.pi, np.pi, n)
        pb = rng.uniform(np.pi, 3.0 * np.pi, n) if ood else rng.uniform(-np.pi, np.pi, n)
        d1 = rng.normal(0.0, 1.0, n)
        X = np.column_stack([V, pa, pb, d1])
        y = -V * np.cos(pa - pb) + rng.normal(0.0, 0.03, n)
        return X, y

    X_tr, y_tr = _sample(700)
    X_va, y_va = _sample(350)
    X_ood, y_ood = _sample(300, ood=True)

    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        feature_units=["vis", "rad", "rad", "noise"],
        strategy={"interaction_order": 2, "enable_periodic": True, "enable_composition": True},
        budget=SessionBudget(max_rounds=10),
        seed=904,
    )
    sess.run()
    assert sess.evaluate_test(X_ood, y_ood)["r2"] > 0.99


def test_rich_primitives_on_demand_recovers_raw_cartesian_gravity_and_stays_silent_on_null():
    """On-demand `rich_primitives='on_demand'` wakes up Log Lens + 1-step composition
    to recover exact inverse-square 2-body gravity F = m1*m2 / ((x1-x2)^2 + (y1-y2)^2)
    from raw Cartesian coordinates (OOD R^2 > 0.97) with 0 false discoveries on null."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(905)
    def _sample(n, *, ood=False):
        xs, ys = [], []
        while len(ys) < n:
            b = n * 2
            m1 = rng.uniform(2.5, 4.5, b) if ood else rng.uniform(0.5, 3.0, b)
            m2 = rng.uniform(2.5, 4.5, b) if ood else rng.uniform(0.5, 3.0, b)
            x1, y1 = rng.uniform(-2.0, 2.0, b), rng.uniform(-2.0, 2.0, b)
            x2, y2 = rng.uniform(-2.0, 2.0, b), rng.uniform(-2.0, 2.0, b)
            r2 = (x1 - x2) ** 2 + (y1 - y2) ** 2
            keep = (r2 >= 0.64) & (r2 <= 12.0)
            m1, m2, x1, y1, x2, y2, r2 = m1[keep], m2[keep], x1[keep], y1[keep], x2[keep], y2[keep], r2[keep]
            d1 = rng.normal(0.0, 1.0, len(m1))
            F = (m1 * m2) / r2 * np.exp(rng.normal(0.0, 0.02, len(m1)))
            xs.append(np.column_stack([m1, m2, x1, y1, x2, y2, d1]))
            ys.append(F)
        return np.vstack(xs)[:n], np.concatenate(ys)[:n]

    X_tr, y_tr = _sample(900)
    X_va, y_va = _sample(450)
    X_ood, y_ood = _sample(400, ood=True)

    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        feature_units=["mass", "mass", "len", "len", "len", "len", "noise"],
        strategy={"interaction_order": 2, "rich_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=12),
        seed=905,
    )
    sess.run()
    assert sess.target_chart == "log"
    assert sess.evaluate_test(X_ood, y_ood)["r2"] > 0.97

    # Pure Gaussian noise null -> 0 false discoveries!
    sn = SANSession(
        X_tr, rng.normal(0.0, 1.0, len(X_tr)),
        X_va, rng.normal(0.0, 1.0, len(X_va)),
        feature_units=["mass", "mass", "len", "len", "len", "len", "noise"],
        strategy={"interaction_order": 2, "rich_primitives": "on_demand"},
        budget=SessionBudget(max_rounds=8),
        seed=906,
    )
    sn.run()
    assert len(sn.active_features) == 0





def test_san_session_review_hardening_edge_cases():
    """Verify all edge cases caught during independent BUG-001..004 reconciliation review:
      1. d=40, order=1 pure even quadratic (no budget starvation of univariate nonlinear features),
      2. d=60, order=2 pure |x0 - x1| (no m<=48 cap on chunked low-RAM abs_diff),
      3. zero-config strategy=None pure |x0 - x1| (stall-triggered pairwise escalation),
      4. binary Prediction.uncertainty.parameter_var populated + all-0 binary split safety + 10-seed binary null FWER 0/10,
      5. dual 'knot'/'threshold' hinge_pos equivalence + validate_advice_safety rejection of bad params."""
    from san.advisers import Advice, AdviceAction, validate_advice_safety
    from san.session import SANSession, SessionBudget
    from san.session.engine import eval_feature_spec, make_feature_spec

    rng = np.random.default_rng(202699)

    # 1. d=40, order=1 pure even quadratic: must NOT be starved by 24 linear slots!
    X40 = rng.uniform(-2.0, 2.0, size=(800, 40))
    y40 = -(X40[:, 0] ** 2 + X40[:, 1] ** 2) + rng.normal(0.0, 0.05, size=800)
    s40 = SANSession(X40[:400], y40[:400], X40[400:], y40[400:], budget=SessionBudget(max_rounds=8), seed=42)
    r1_kinds = {c.kind for c in s40._generate_autonomous_candidates()}
    assert "square" in r1_kinds
    s40.run()
    fids40 = {sp.feature_id for sp in s40.active_features}
    assert "square_0" in fids40 and "square_1" in fids40

    # 2. d=60, order=2 pure abs_diff: must NOT be skipped by m <= 48 cap!
    X60 = rng.uniform(-2.0, 2.0, size=(800, 60))
    y60 = np.abs(X60[:, 0] - X60[:, 1]) + rng.normal(0.0, 0.05, size=800)
    s60 = SANSession(
        X60[:400], y60[:400], X60[400:], y60[400:],
        strategy={"interaction_order": 2}, budget=SessionBudget(max_rounds=6), seed=42,
    )
    s60.run()
    assert "abs_diff_0_1" in {sp.feature_id for sp in s60.active_features}

    # 3. Zero-config (strategy=None, prior=None) pure abs_diff escalates on stall
    X8 = rng.uniform(-2.0, 2.0, size=(700, 8))
    y8 = np.abs(X8[:, 0] - X8[:, 1]) + rng.normal(0.0, 0.05, size=700)
    s_zc = SANSession(X8[:350], y8[:350], X8[350:], y8[350:], prior=None, budget=SessionBudget(max_rounds=8), seed=42)
    s_zc.run()
    assert "abs_diff_0_1" in {sp.feature_id for sp in s_zc.active_features}

    # 4. Binary epistemic parameter_var + degenerate all-0 binary split + 10-seed binary null FWER 0/10
    Xb = rng.normal(size=(500, 8))
    yb = (rng.random(500) < 1.0 / (1.0 + np.exp(-2.2 * Xb[:, 0]))).astype(np.float64)
    sb = SANSession(Xb[:250], yb[:250], Xb[250:], yb[250:], budget=SessionBudget(max_rounds=4), seed=42)
    sb.run()
    pb = sb.predict(Xb[:20])
    assert sb.task == "binary" and sb._is_binary_target is True
    assert pb.uncertainty is not None and pb.uncertainty.parameter_var is not None
    assert np.all(np.isfinite(pb.uncertainty.parameter_var)) and float(np.mean(pb.uncertainty.parameter_var)) > 0.0

    # Degenerate all-0 binary split must still detect binary cleanly without crashing!
    sb0 = SANSession(Xb[:100], np.zeros(100), Xb[100:200], np.zeros(100), budget=SessionBudget(max_rounds=2), seed=42)
    assert sb0.task == "binary" and sb0._is_binary_target is True
    sb0.step()

    # 10-seed binary null FWER <= 5% (target 0/10)
    bin_fp = 0
    for sd in range(10):
        rn = np.random.default_rng(9500 + sd)
        Xn = rn.normal(size=(400, 8))
        yn = rn.integers(0, 2, size=400).astype(np.float64)
        sn = SANSession(
            Xn[:240], yn[:240], Xn[240:], yn[240:],
            strategy={"interaction_order": 2, "max_candidates": 48},
            budget=SessionBudget(max_rounds=6), kraft_alpha=0.05, seed=sd,
        )
        sn.run()
        if len(sn.active_features) > 0:
            bin_fp += 1
    assert bin_fp == 0, f"Binary null FWER={bin_fp}/10"

    # 5. Dual 'knot' / 'threshold' equivalence on hinge_pos + strict safety validation
    sp_k = make_feature_spec("hinge_pos", [0], params={"knot": -10.0})
    sp_t = make_feature_spec("hinge_pos", [0], params={"threshold": -10.0})
    assert sp_k.feature_id == sp_t.feature_id
    assert float(eval_feature_spec(sp_k, np.array([[-5.0]]))[0]) == pytest.approx(5.0)
    assert float(eval_feature_spec(sp_t, np.array([[-5.0]]))[0]) == pytest.approx(5.0)

    for bad_p in ({"knot": "bad"}, {"threshold": "bad"}, {"knot": True}, {"threshold": False}):
        ok_b, _ = validate_advice_safety(
            Advice(
                adviser_name="t", adviser_kind="algorithmic", category="invent_representation",
                actions=[AdviceAction(action_type="propose_feature", params={"kind": "hinge_pos", "indices": [0], "params": bad_p})],
            ),
            n_features=6,
        )
        assert ok_b is False

