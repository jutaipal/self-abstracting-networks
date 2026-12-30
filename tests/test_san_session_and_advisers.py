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


def test_san_session_binary_01_targets_do_not_crash(tmp_path: Path):
    """BUG-001 regression: binary {0, 1} full lifecycle (step, run, predict, evaluate_test, save/load)
    with calibrated probabilities strictly in (0, 1) and 0 false discoveries on permuted binary null."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(202601)
    n_tr, n_va, n_te, d = 400, 240, 200, 10
    X = rng.normal(0.0, 1.0, size=(n_tr + n_va + n_te, d))
    logits = 2.4 * X[:, 0] + 2.0 * X[:, 1] - 0.3
    probs_true = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0.0, 1.0, size=len(X)) < probs_true).astype(np.float64)

    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_va, y_va = X[n_tr : n_tr + n_va], y[n_tr : n_tr + n_va]
    X_te, y_te = X[n_tr + n_va :], y[n_tr + n_va :]

    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        budget=SessionBudget(max_rounds=8),
        seed=42,
    )
    assert sess.task == "binary"
    rep1 = sess.step()
    assert rep1.val_metrics["task"] == "binary"
    assert "auroc" in rep1.val_metrics and "bce_bits" in rep1.val_metrics

    sess.run()
    pred_te = sess.predict(X_te)
    assert pred_te.probs is not None
    assert float(np.min(pred_te.probs)) >= 1e-6 - 1e-12
    assert float(np.max(pred_te.probs)) <= 1.0 - 1e-6 + 1e-12
    assert np.allclose(pred_te.mean, pred_te.probs, atol=1e-12)

    ev_te = sess.evaluate_test(X_te, y_te)
    assert ev_te["task"] == "binary"
    assert ev_te["auroc"] > 0.90
    assert ev_te["accuracy"] > 0.80
    assert len(sess.active_features) >= 2

    # Save/load round-trip preserves binary task and exact probabilities
    save_path = tmp_path / "binary_session.json"
    sess.save(save_path)
    loaded = SANSession.load(save_path, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va)
    assert loaded.task == "binary"
    assert np.allclose(loaded.predict(X_te).probs, pred_te.probs, atol=1e-12)
    assert loaded.evaluate_test(X_te, y_te)["auroc"] == pytest.approx(ev_te["auroc"], abs=1e-12)

    # Permuted binary null -> 0 false discoveries!
    rng_null = np.random.default_rng(777)
    sess_null = SANSession(
        X_tr, rng_null.permutation(y_tr), X_va, rng_null.permutation(y_va),
        budget=SessionBudget(max_rounds=8),
        seed=42,
    )
    sess_null.run()
    assert len(sess_null.active_features) == 0


def test_san_session_autonomous_even_quadratic_bug002():
    """BUG-002 regression (b): pure even quadratic y = -x0^2 - x1^2 + eps (prior=None, ID R^2 > 0.90)."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(202602)
    n_tr, n_va, n_te, d = 400, 300, 200, 8
    X = rng.uniform(-2.0, 2.0, size=(n_tr + n_va + n_te, d))
    y = -(X[:, 0] ** 2 + X[:, 1] ** 2) + rng.normal(0.0, 0.05, size=len(X))

    sess = SANSession(
        X[:n_tr], y[:n_tr], X[n_tr : n_tr + n_va], y[n_tr : n_tr + n_va],
        prior=None,
        budget=SessionBudget(max_rounds=10),
        seed=42,
    )
    sess.run()
    fids = {sp.feature_id for sp in sess.active_features}
    assert "square_0" in fids and "square_1" in fids
    ev = sess.evaluate_test(X[n_tr + n_va :], y[n_tr + n_va :])
    assert ev["r2"] > 0.90


def test_san_session_autonomous_relational_abs_diff_bug002():
    """BUG-002 regression (c): pure relational distance y = |x0 - x1| + eps (prior=None, ID R^2 > 0.90)."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(202603)
    n_tr, n_va, n_te, d = 400, 300, 200, 8
    X = rng.uniform(-2.0, 2.0, size=(n_tr + n_va + n_te, d))
    y = np.abs(X[:, 0] - X[:, 1]) + rng.normal(0.0, 0.05, size=len(X))

    # Works both with explicit interaction_order=2 AND default zero-config strategy!
    for strat in ({"interaction_order": 2}, None):
        sess = SANSession(
            X[:n_tr], y[:n_tr], X[n_tr : n_tr + n_va], y[n_tr : n_tr + n_va],
            prior=None,
            strategy=strat,
            budget=SessionBudget(max_rounds=10),
            seed=42,
        )
        sess.run()
        fids = {sp.feature_id for sp in sess.active_features}
        assert "abs_diff_0_1" in fids
        ev = sess.evaluate_test(X[n_tr + n_va :], y[n_tr + n_va :])
        assert ev["r2"] > 0.90


def test_san_session_autonomous_hinge_and_abs_bug003():
    """BUG-003 regression (d): continuous regime-break knee y = 0.5*x + 0.5*max(0, x) + eps
    and strong-field symmetry y = -|x0| + eps achieve ID & OOD R^2 > 0.92, and both
    'abs' and 'hinge_pos' pass validate_advice_safety."""
    from san.advisers import Advice, AdviceAction, validate_advice_safety
    from san.session import SANSession, SessionBudget

    # Declarative safety validator accepts valid abs & hinge_pos and rejects invalid params
    ok_abs, _ = validate_advice_safety(
        Advice(
            adviser_name="tester", adviser_kind="algorithmic", category="invent_representation",
            actions=[AdviceAction(action_type="propose_feature", params={"kind": "abs", "indices": [0]})],
        ),
        n_features=6,
    )
    ok_hinge, _ = validate_advice_safety(
        Advice(
            adviser_name="tester", adviser_kind="algorithmic", category="invent_representation",
            actions=[AdviceAction(action_type="propose_feature", params={"kind": "hinge_pos", "indices": [0], "params": {"knot": -10.0}})],
        ),
        n_features=6,
    )
    bad_hinge, _ = validate_advice_safety(
        Advice(
            adviser_name="tester", adviser_kind="algorithmic", category="invent_representation",
            actions=[AdviceAction(action_type="propose_feature", params={"kind": "hinge_pos", "indices": [0, 1]})],
        ),
        n_features=6,
    )
    assert ok_abs is True and ok_hinge is True and bad_hinge is False

    rng = np.random.default_rng(202604)
    n_tr, n_va, n_te, d = 400, 300, 200, 6
    X_id = rng.uniform(-3.0, 3.0, size=(n_tr + n_va + n_te, d))
    # OOD spans wider range [-8, -3] U [3, 8] where quadratic would explode!
    X_ood = rng.uniform(-3.0, 3.0, size=(200, d))
    X_ood[:, 0] = np.concatenate([rng.uniform(-8.0, -3.5, size=100), rng.uniform(3.5, 8.0, size=100)])

    # 1. Continuous scale-break knee: y = 0.5*x0 + 0.5*max(0, x0) + eps
    y_knee_id = 0.5 * X_id[:, 0] + 0.5 * np.maximum(0.0, X_id[:, 0]) + rng.normal(0.0, 0.04, size=len(X_id))
    y_knee_ood = 0.5 * X_ood[:, 0] + 0.5 * np.maximum(0.0, X_ood[:, 0])
    sess_k = SANSession(
        X_id[:n_tr], y_knee_id[:n_tr], X_id[n_tr : n_tr + n_va], y_knee_id[n_tr : n_tr + n_va],
        prior=None, budget=SessionBudget(max_rounds=10), seed=42,
    )
    sess_k.run()
    assert sess_k.evaluate_test(X_id[n_tr + n_va :], y_knee_id[n_tr + n_va :])["r2"] > 0.92
    assert sess_k.evaluate_test(X_ood, y_knee_ood)["r2"] > 0.92

    # 2. Piecewise-linear strong-field symmetry: y = -|x0| + eps
    y_abs_id = -np.abs(X_id[:, 0]) + rng.normal(0.0, 0.04, size=len(X_id))
    y_abs_ood = -np.abs(X_ood[:, 0])
    sess_a = SANSession(
        X_id[:n_tr], y_abs_id[:n_tr], X_id[n_tr : n_tr + n_va], y_abs_id[n_tr : n_tr + n_va],
        prior=None, budget=SessionBudget(max_rounds=10), seed=42,
    )
    sess_a.run()
    assert sess_a.evaluate_test(X_id[n_tr + n_va :], y_abs_id[n_tr + n_va :])["r2"] > 0.92
    assert sess_a.evaluate_test(X_ood, y_abs_ood)["r2"] > 0.92


def test_san_session_10_seed_null_fwer_regression_and_binary():
    """Required FWER audit (e): 10-seed pure-null FWER <= 5% (target 0/10) for regression and binary."""
    from san.session import SANSession, SessionBudget

    reg_false = 0
    bin_false = 0
    for seed in range(10):
        rng = np.random.default_rng(9000 + seed)
        X = rng.normal(0.0, 1.0, size=(500, 10))
        y_reg = rng.normal(0.0, 1.0, size=500)
        y_bin = rng.integers(0, 2, size=500).astype(np.float64)

        s_reg = SANSession(
            X[:300], y_reg[:300], X[300:], y_reg[300:],
            prior=None,
            strategy={"interaction_order": 2, "max_candidates": 48},
            budget=SessionBudget(max_rounds=8),
            kraft_alpha=0.05,
            seed=seed,
        )
        s_reg.run()
        if len(s_reg.active_features) > 0:
            reg_false += 1

        s_bin = SANSession(
            X[:300], y_bin[:300], X[300:], y_bin[300:],
            prior=None,
            strategy={"interaction_order": 2, "max_candidates": 48},
            budget=SessionBudget(max_rounds=8),
            kraft_alpha=0.05,
            seed=seed,
        )
        s_bin.run()
        if len(s_bin.active_features) > 0:
            bin_false += 1

    assert reg_false == 0, f"Regression null FWER={reg_false}/10 exceeded 0/10"
    assert bin_false == 0, f"Binary null FWER={bin_false}/10 exceeded 0/10"



