"""Finite rank bounds and the distinction between a first move and a whole policy."""
import unittest
from fractions import Fraction
from itertools import product

from san.hasa.urhasa import Inconsistent, Probe, Schema, UrHASA, calibrate


def schedule(mask, budget, e=0, bound=1, prices=(1, 1)):
    rows = list(product(range(2), repeat=2))
    a = [("a", x, (mask >> i) & 1) for i, x in enumerate(rows)]
    b = [("b", x, int(i == 0)) for i, x in enumerate(rows)]
    probes = (Probe("left", "a", (0, 0), prices[0]), Probe.pair(0, cost=prices[1]))
    h = 22+budget//min(prices)
    pairs = ([(0, 1)]*bound + [(1, 1)]*(h-bound))*9
    return UrHASA.calibrated(a[1:]*3+a[:1], b*3, pairs=pairs, risk="1/10", error=e,
                             budget=budget, probes=probes, arities=(2,),
                             left=Schema(range(2), {"a": 2}), right=Schema(range(2), {"b": 2}))


class CalibrationTests(unittest.TestCase):
    def test_finite_rank_including_ties(self):
        for scores in product(range(3), repeat=4):
            for k in range(1, 5):
                misses = 0
                for i, truth in enumerate(scores):
                    pairs = [(0, int(j < s)) for t, s in enumerate(scores) if i != t
                             for j in range(2)]
                    c = calibrate(pairs, 2, risk=1-Fraction(k, 4))
                    self.assertEqual(c.rank, k)
                    misses += truth > c.bound
                self.assertLessEqual(misses, 4-k)

    def test_small_archive_and_incomplete_block(self):
        pairs = [(0,0)]*17
        c = calibrate(pairs, 2, risk="0.1")
        self.assertTrue(c.vacuous)
        self.assertEqual((c.pairs_used, c.unused_pairs), (16, 1))
        self.assertEqual(calibrate(pairs+[(1,1)], 2, risk="0.1").bound, 0)
        self.assertEqual(calibrate(pairs, 2, risk=0).bound, 2)
        self.assertEqual(calibrate([], 0).bound, 0)
        with self.assertRaises(ValueError):
            calibrate([], 3, risk=1)

    def test_first_action_is_not_a_lifetime_restriction(self):
        a = schedule(7, 2)
        d = a.decide()
        self.assertEqual((d.action, d.stop, d.repeat, d.new), ("repeat", 4, 20, 8))
        self.assertEqual(d.policy.guaranteed, max(d.stop, d.repeat, d.new))
        self.assertEqual(a.spent_range, (0, 1))
        b = a.observe(a.probes[0], 0)
        self.assertIs(a.calibration, b.calibration)
        self.assertEqual((b.budget, b.spent_range), (1, (1, 1)))
        self.assertEqual(b.decide().policy.guaranteed, d.policy.after(0).guaranteed)
        self.assertEqual(a.budget, 2)
        self.assertEqual(schedule(0, 3).decide().action, "new")
        self.assertEqual(schedule(7, 1, "1/4").decide().action, "new")

    def test_price_and_seen_status(self):
        a = schedule(7, 2, prices=(2, 1))
        self.assertIsNotNone(a.decide().repeat)
        b = a.observe(a.probes[1], 0)
        self.assertIsNone(b.decide().new)
        self.assertIsNotNone(b.decide().repeat)
        with self.assertRaises(ValueError):
            b.observe(a.probes[0], 1)
        with self.assertRaises(ValueError):
            a.observe(Probe.pair(1), 0)
        self.assertEqual(schedule(7, 3, prices=(2, 3)).calibration.horizon, 23)

    def test_ambiguous_history_without_calibration(self):
        s = Schema(range(2), {"a": 1})
        a = UrHASA.calibrated([("a",(0,),0)]*3, [], left=s, right=s,
                              anchors=[(0, 0)], budget=3)
        self.assertTrue(a.calibration.vacuous)
        self.assertEqual(a.spent_range, (0, 4))
        self.assertEqual(a.decide().action, "stop")
        self.assertIn(Probe.pair(0), a.seen)
        self.assertEqual(a.observe(Probe.pair(0), 1).lab.coverage, a.lab.coverage)

    def test_no_silent_recalibration(self):
        s = Schema(range(2), {"a": 1})
        with self.assertRaises(Inconsistent):
            UrHASA.calibrated([("a",(0,),0), ("a",(0,),1)], [], left=s, right=s,
                              pairs=[(1,1)]*100, budget=1)
        a = schedule(7, 3, bound=0)
        with self.assertRaises(Inconsistent):
            a.observe(a.probes[0], 0)
        d = schedule(7, 0).decide()
        self.assertEqual((d.action, d.repeat, d.new), ("stop", None, None))


if __name__ == "__main__":
    unittest.main()
