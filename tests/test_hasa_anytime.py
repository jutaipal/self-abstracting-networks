"""Calendar, release and accounting invariants. Runs with unittest or pytest."""
from dataclasses import replace
import math
import unittest

import numpy as np

from san.hasa import (
    DataTypeSpec, ExperimentCalendar, ExperimentalDirectionHead, HASAOrchestrator,
    MissionSpec, ModelDiagnosticsForExperiment, PillarProposal, RivalQuestion,
    StableRelease, Tier0Gatekeeper, score_trajectory,
)
from san.hasa.experimental_direction import LATENT_FAILURE_AXES


def spec(name, cost, days, precision):
    return DataTypeSpec(name, "scalar", "synthetic", "unit", cost, cycle_days=days,
                        max_units_per_wave=1, half_saturation=1., snr_per_unit=precision,
                        diagnostic_affinities={"representation_ceiling": 1.0})


class CalendarTests(unittest.TestCase):
    def setUp(self):
        self.head = ExperimentalDirectionHead(
            [spec("a", 1, 1, 2), spec("b", 1, 2, 2), spec("slow", 2, 12, 15)],
            target_operator=np.eye(len(LATENT_FAILURE_AXES))[0],
            objective_mode="goal_variance_reduction")
        self.diag = ModelDiagnosticsForExperiment(1, 0, 0)

    def plan(self, **kw):
        return ExperimentCalendar(14, 2, **kw).plan(self.head, self.diag, 2)

    def test_equal_money_and_shared_axis(self):
        base = self.head.plan_with_budget(self.diag, 2)
        self.assertEqual([a.name for a in base.allocations], ["slow"])
        early = self.plan()
        self.assertEqual([a.name for a in early.launches], ["a", "b"])
        self.assertEqual(early.cost_usd, 2)
        self.assertAlmostEqual(early.terminal_gain, 1 - 1 / 5)
        self.assertAlmostEqual(early.incremental_gain_days, 2/3 + 12 * .8)
        self.assertEqual(self.plan(terminal_days=100).launches[0].name, "slow")
        self.assertEqual(self.plan(), early)

    def test_waiting_already_paid(self):
        p = self.plan(pending_days={"a": 1})
        self.assertEqual([j.name for j in p.launches], ["b"])
        self.assertEqual(p.cost_usd, 1)
        self.assertAlmostEqual(p.incremental_gain_days, 12 * (1/3 - 1/5))
        self.assertFalse(self.plan(pending_days={"a": 10, "b": 20}).launches)
        self.assertFalse(ExperimentCalendar(0.5, 2).plan(self.head, self.diag, 2).launches)

    def test_disagreement_is_paid_once(self):
        q = RivalQuestion("test", 0, 1, .25, ("a", "b"), .5)
        p = self.plan(questions=(q,))
        self.assertAlmostEqual(p.incremental_gain_days - self.plan().incremental_gain_days, .5*13)
        self.assertEqual(self.plan(questions=(replace(q, tolerance=.5),)), self.plan())
        urgent = replace(q, sources=("slow",), weight=6)
        self.assertEqual(self.plan(questions=(urgent,)).launches[0].name, "slow")
        self.assertEqual(self.plan(questions=(replace(urgent, weight=.01),)).uncovered, ("test",))

    def test_limits(self):
        for kw in (dict(units={"a": 2}), dict(terminal_days=math.inf),
                   dict(pending_days={"bad": 1}), dict(pending_days={"a": -1})):
            with self.assertRaises(ValueError):
                self.plan(**kw)
        self.head.exact_search_node_limit = 2
        with self.assertRaises(ValueError):
            self.plan()

    def test_opt_in_payload(self):
        rng = np.random.default_rng(987)
        data = {f"{v}_{s}": rng.normal(size=8 if v == "y" else (8, 1))
                for v in ("X", "y") for s in ("train", "screen", "confirm")}

        def run(calendar):
            return HASAOrchestrator(
                MissionSpec("pilot", "prediction"), **data, future_calendar=calendar,
                future_direction_head=self.head, future_budget_usd=2
            ).run(max_cycles=0).future_directions

        old, new = run(None), run(ExperimentCalendar(14, 2))
        self.assertNotIn("calendar_plan", old)
        self.assertEqual(new.pop("calendar_plan")["horizon_days"], 14)
        self.assertEqual(old, new)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(909)
        xs, xc = rng.normal(size=(2, 128))
        ys, yc = (xs, xc) + rng.normal(scale=.05, size=(2, 128))
        gate = Tier0Gatekeeper(MissionSpec("test", "loss"), yc, y_screen=ys)
        self.ev = gate.evaluate_and_gate(
            PillarProposal("v2", "2A_symbolic_asa", xs, xc), cycle_idx=1)
        self.assertTrue(self.ev.accepted)
        self.r = StableRelease("v1", target=.1, catastrophic=.8)

    def batch(self, ids, a, b):
        return self.r.review(candidate="v2", against="v1", group_ids=ids,
                             incumbent_loss=a, candidate_loss=b)

    def test_authority(self):
        with self.assertRaises(ValueError):
            self.r.begin(replace(self.ev, accepted=False), against="v1")
        with self.assertRaises(ValueError):
            self.r.begin(self.ev, against="stale")
        with self.assertRaises(ValueError):
            self.batch(["x"], [1], [0])

    def test_two_batches_and_no_recycling(self):
        self.r.begin(self.ev, against="v1")
        a = self.batch(["a"], [.6], [0])
        self.assertEqual(a.reason, "gather_more")
        self.assertAlmostEqual(a.required_bits, math.log2(40))
        with self.assertRaises(ValueError):
            self.batch(["a"], [.6], [0])
        with self.assertRaises(ValueError):
            self.batch(["b", "b"], [.6]*2, [0]*2)
        with self.assertRaises(ValueError):
            self.batch(["x"], [np.nan], [0])
        b = self.batch(list(map(str, range(100))), [.6]*100, [0]*100)
        self.assertEqual((b.groups_seen, b.reason, self.r.live), (101, "promote", "v2"))
        self.assertFalse(b.needs_review)
        with self.assertRaises(ValueError):
            self.r.monitor(against="v2", group_ids=["a"], incumbent_loss=[.5])
        self.assertTrue(self.r.monitor(against="v2", group_ids=["fresh"], incumbent_loss=[.5]))

    def test_empirical_tail_veto_and_restart(self):
        self.r.begin(self.ev, against="v1")
        x = self.batch(list(map(str, range(100))), [.7]*100, [1]+[0]*99)
        self.assertGreater(x.evidence_bits, x.required_bits)
        self.assertEqual(x.reason, "tail_regression")
        self.r.close()
        self.r.begin(self.ev, against="v1")
        with self.assertRaises(ValueError):
            self.batch(["0"], [1], [0])
        z = self.batch(["more"], [.6], [0])
        self.assertEqual((z.groups_seen, z.comparison, z.reason), (1, 2, "gather_more"))
        self.assertAlmostEqual(z.required_bits, math.log2(120))

    def test_provisional_point_policy(self):
        self.r = StableRelease("v1", target=.1, catastrophic=.8, policy="point")
        self.r.begin(self.ev, against="v1")
        x = self.batch(["a", "b"], [.7, .7], [1., 0.])
        self.assertEqual(x.reason, "tail_regression")
        y = self.batch(["c"], [.21], [.2])
        self.assertEqual((y.policy, y.required_bits, y.reason), ("point", None, "promote"))
        self.assertTrue(y.needs_review)

    def test_known_pair_scale_and_violation(self):
        ids = [f"unit{i}" for i in range(20)]
        self.r.begin(self.ev, against="v1", paired_bound=.01)
        with self.assertRaisesRegex(ValueError, "bound violated"):
            self.batch(["bad"], [.3], [.1])
        with self.assertRaisesRegex(ValueError, "open comparison"):
            self.batch(ids, [.01]*20, [0]*20)
        self.r.begin(self.ev, against="v1", paired_bound=.01)
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.batch(["bad"], [0], [0])
        self.assertEqual(self.batch(ids, [.01]*20, [0]*20).reason, "promote")

    def test_trajectory(self):
        pts = [(0, .8), (1, .1), (5, .2), (7, .05)]
        t = score_trajectory(pts, horizon_days=10, target=.1)
        self.assertEqual((t.first_entry_day, t.sustained_entry_day, t.relapses), (1, 7, 1))
        self.assertAlmostEqual(t.loss_days, 1.75)
        self.assertEqual(t.days_above_target, 3)
        self.assertIsNone(score_trajectory(pts[:-1], horizon_days=10, target=.1).sustained_entry_day)
        with self.assertRaises(ValueError):
            score_trajectory(pts, horizon_days=7, target=.1)


if __name__ == "__main__":
    unittest.main()
