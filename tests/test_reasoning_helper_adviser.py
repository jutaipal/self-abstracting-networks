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
