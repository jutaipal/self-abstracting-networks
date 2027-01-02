"""Regression tests for RH-01. Includes the original archived linear task."""
from pathlib import Path
import json

import numpy as np
from san.advisers import ReasoningHelperAdviser, AdviserBudget
from san.session import SANSession


def test_rh01_thresholds_and_legacy_precedence():
    helper = ReasoningHelperAdviser()
    for r2, cat, warn in [(.7, .05, False), (.7, .05001, True), (.69999, .2, False)]:
        audit = helper.audit_context({"val_metrics": {"r2": r2, "cat_rate": cat}})
        assert ("F45" in audit.triggered_failure_modes) == warn
    screen = {"val_metrics": {"r2": .99, "cat_rate": .7}}
    for old in [{"val_r2": 0.}, {"metrics": {"val_r2": 0.}}, {"catastrophic_rate": 0.}]:
        assert "F45" not in helper.audit_context({**screen, **old}).triggered_failure_modes
    for c in [{"val_metrics": None}, {"val_metrics": []}, {"val_confirm": screen["val_metrics"]}]:
        assert helper.audit_context(c).maturity_policy.phase == "bootstrap"


def test_rh01_replay_archived_screens():
    target = Path(__file__).resolve().parents[1] / "benchmarks/attribution/helper_trials.json"
    old = json.loads(target.read_bytes())
    helper = ReasoningHelperAdviser()
    events = [ev for row in old["rows"] for ev in row.get("events", [])]
    assert len(events) == 565 and all("F45" not in flags for _, _, flags in events)
    flagged = 0
    for fit, cat, _ in events:
        ctx = {"val_metrics": {"r2": fit, "cat_rate": cat}}
        reply = helper.advise(ctx, [], AdviserBudget())
        triggered = reply is not None and "F45" in reply.metadata["audit"]["triggered_failure_modes"]
        assert triggered == (fit >= .70 and cat > .05)
        flagged += triggered
    assert flagged == 80


def test_rh01_real_screen_dispatch():
    seed = 712300
    rng = np.random.default_rng([seed, 0])
    X = rng.normal(size=(940, 8))
    X[:, 1] = .96 * X[:, 0] + .28 * X[:, 1]
    X[:, 2:5] = np.sign(X[:, 2:5])
    X[:, 5:7] = X[:, 5:7] > .70
    X[:, 7] = rng.normal(size=len(X))
    eps = rng.normal(size=len(X))
    X = X[:, rng.permutation(8)]
    for coef, sigma, warn, phase in [(3., 1., True, 'developed_progressing'),
                                     (12., .1, False, 'saturated_noise_floor'),
                                     (12., 1., True, 'saturated_noise_floor')]:
        # Locate the original column by reproducing the permutation from the archived row.
        old = Path(__file__).resolve().parents[1] / "benchmarks/attribution/helper_trials.json"
        row = next(r for r in json.loads(old.read_bytes())["rows"]
                   if r['seed']==seed and r['task']=='linear' and r['arm']=='helper')
        y = coef * X[:, row["perm"].index(7)] + sigma * eps
        h = ReasoningHelperAdviser()
        s = SANSession(X[:300], y[:300], X[300:540], y[300:540], seed=seed,
                       cat_threshold=1.5, task="regression", adviser=h)
        assert not np.intersect1d(s._val_screen_idx, s._val_confirm_idx).size
        assert 'F45' not in h.audit_context(s.inspect()).triggered_failure_modes
        s.step()
        ctx = s.inspect()
        audit = h.audit_context(ctx)
        assert audit.maturity_policy.phase == phase
        if coef == 3.:
            assert np.allclose([ctx['val_metrics']['r2'], ctx['val_metrics']['cat_rate']],
                               row['events'][1][:2])
        report = s.step()
        checks = [name for iv in report.interventions for a in iv.actions
                  for name in a['params'].get('checks', [])]
        assert ('f45_orthogonal_metric_vector_and_rare_strata' in checks) == warn
