"""Checks for RH-02, RH-03 and the RH-T1 isolation comparison."""
import numpy as np

from san.advisers import AdviserBudget, CompositeAdviser, Question, ReasoningHelperAdviser
from san.session import SANSession, SessionBudget


def test_stalled_high_fit_uses_screen_evidence_and_preserves_explicit_headroom():
    h = ReasoningHelperAdviser()
    ctx = dict(n_features=4, stall_streak=1, val_metrics=dict(r2=.997, cat_rate=.01))
    q = Question("stall", 2, "discovery_barrier", "residual screen",
                 diagnostics={"top_residual_pairs": [{"i": 1, "j": 3, "corr": .4}]})
    for rate in (.01, .08):
        ctx["val_metrics"]["cat_rate"] = rate
        adv = h.advise(ctx, [q], AdviserBudget())
        flags = adv.metadata["audit"]["triggered_failure_modes"]
        assert "F34" in flags and "F42" not in flags
        assert ("F45" in flags) == (rate > .05)
        assert any(a.params.get("interaction_order") == 2 for a in adv.actions)
    assert "F42" in h.audit_context(dict(ctx, residual_headroom_bits=0.), [q]).triggered_failure_modes
    assert "F34" in h.audit_context(dict(ctx, residual_headroom_bits=2.), []).triggered_failure_modes
    # High tail loss warrants a diagnostic. Alone it cannot establish predictable structure.
    alone = h.audit_context(ctx)
    assert {"F42", "F45"} <= set(alone.triggered_failure_modes)
    assert "F34" not in alone.triggered_failure_modes
    assert "F34" not in h.audit_context(dict(ctx, stall_streak=0), [q]).triggered_failure_modes


def test_helper_billing_once_standalone_session_and_composite():
    class Recorder(ReasoningHelperAdviser):
        def __init__(self, name):
            super().__init__(name=name)
            self.replies = []

        def advise(self, context, questions, budget):
            # Force one valid local diagnostic per round, independent of model quality.
            res = super().advise(dict(context, adviser_slop_rate=.6), questions, budget)
            if res is not None:
                self.replies.append(res.wall_seconds)
            return res

    h = ReasoningHelperAdviser()
    b = AdviserBudget(max_calls=1)
    assert h.advise({}, [], b) is None and b.calls_used == 0 and b.wall_used == 0
    reply = h.advise({"stall_streak": 1}, [], b)
    assert b.calls_used == 1 and b.wall_used == reply.wall_seconds
    assert h.advise({"stall_streak": 1}, [], b) is None
    rng = np.random.default_rng(917)
    X = rng.normal(size=(400, 4))
    y = 3 * X[:, 1] + rng.normal(size=400)
    for n, cap, expected in [(1, 2, [2]), (2, 2, [1, 1]), (2, 1, [1, 0])]:
        children = [Recorder(f"local{i}") for i in range(n)]
        adv = children[0] if n == 1 else CompositeAdviser(children)
        s = SANSession(X[:240], y[:240], X[240:], y[240:], seed=917, adviser=adv,
                       budget=SessionBudget(max_rounds=4, adviser_budget=AdviserBudget(max_calls=cap)))
        s.run()
        assert [len(c.replies) for c in children] == expected
        ledger = s.budget.adviser_budget
        assert ledger.calls_used == cap
        assert ledger.wall_used == sum(sum(c.replies) for c in children)


def test_masked_interactions_get_a_confirmed_search_despite_high_fit():
    rng = np.random.default_rng(773)
    X = rng.normal(size=(1440, 8))
    X[:, 1:3] = np.sign(X[:, 1:3])
    X[:, 3:5] = rng.random((1440, 2)) < .16
    y = 12*X[:, 0] + .4*X[:, 1]*X[:, 2] - 3*X[:, 3]*X[:, 4] + rng.normal(0, .35, len(X))
    h = ReasoningHelperAdviser()
    s = SANSession(X[:800], y[:800], X[800:], y[800:], seed=773, adviser=h,
                   task="regression", cat_threshold=1.5, budget=SessionBudget(max_rounds=14))
    while s.status == "READY" and not s.stall_streak:
        s.step()
    ctx = s.inspect()
    assert ctx["val_metrics"]["r2"] > .96 and ctx["val_metrics"]["cat_rate"] <= .05
    assert "F34" in h.audit_context(ctx, s.formulate_questions()).triggered_failure_modes
    s.run()
    assert {(1, 2), (3, 4)} <= {tuple(sorted(f.indices)) for f in s.active_features}


def _scores(metrics):
    return {k: v for k, v in metrics.items() if k != "eval_wall_seconds"}


def test_rh01_screen_contract_and_confirmation_isolation():
    """Exercise real inspection and dispatch, including the two maturity regimes."""
    class Recorder(ReasoningHelperAdviser):
        def __init__(self):
            super().__init__()
            self.events = []

        def advise(self, context, questions, budget):
            audit = self.audit_context(context, questions)
            reply = super().advise(context, questions, budget)
            actions = [] if reply is None else [a.to_dict() for a in reply.actions]
            self.events.append((_scores(context["val_metrics"]), audit.to_dict(), actions))
            return reply

    rng = np.random.default_rng(712300)
    X = rng.normal(size=(540, 4))
    for scale, noise, warning, saturated in [(3., 1., True, False), (12., 1., True, True),
                                              (12., .1, False, True)]:
        y = scale * X[:, 0] + noise * rng.normal(size=len(X))
        adviser = Recorder()
        s = SANSession(X[:300], y[:300], X[300:], y[300:].copy(), adviser=adviser,
                       seed=712300, cat_threshold=1.5, task="regression")
        assert not set(s._val_confirm_idx) & set(s._val_screen_idx)
        s.step()
        # Perturb only the labels hidden from the adviser, holding the fitted state fixed.
        first = s.inspect()
        questions = s.formulate_questions()
        adviser.advise(first, questions, AdviserBudget())
        original = s.y_val.copy()
        s.y_val[s._val_confirm_idx] += 1000.
        adviser.advise(s.inspect(), s.formulate_questions(), AdviserBudget())
        assert adviser.events[-1] == adviser.events[-2]
        s.y_val[:] = original
        s.step()
        metrics, audit, actions = adviser.events[-1]
        assert metrics == _scores(first["val_metrics"])
        assert metrics["r2"] >= .70
        assert (metrics["cat_rate"] > .05) == warning
        assert ("F45" in audit["triggered_failure_modes"]) == warning
        assert (audit["maturity_policy"]["phase"] == "saturated_noise_floor") == saturated
        assert any("f45_orthogonal_metric_vector_and_rare_strata" in
                   a["params"].get("checks", []) for a in actions) == warning
        assert "F45" not in adviser.events[0][1]["triggered_failure_modes"]


