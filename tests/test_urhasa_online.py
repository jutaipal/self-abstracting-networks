"""Archive-free experiment planning, including adaptive stopping."""
import unittest
from fractions import Fraction as F
from itertools import product
from math import comb

from san.hasa.urhasa import DiscoveryLimit, Limits, Probe, Schema, UrHASA
from san.hasa.urhasa.online import _likelihoods


def fit(b=8, **kwargs):
    return UrHASA.online(left=Schema((0, 1), {"a": 1}), right=Schema((0, 1), {"b": 1}),
                         budget=b, risk="1/10", **kwargs)


class OnlineTests(unittest.TestCase):
    def test_exact_mixture_by_polynomial_integration(self):
        scale, weights, _ = _likelihoods(12, 1, F(1, 10))
        for n, row in enumerate(weights):
            for d, mass in enumerate(row):
                integral = sum(F((-1)**j*comb(n-d, j), (d+j+1)*2**(d+j))
                               for j in range(n-d+1))
                self.assertEqual(F(mass, scale), integral)
                if n < 12:
                    self.assertEqual(mass, weights[n+1][d]+weights[n+1][d+1])

    def test_one_budget_and_price(self):
        a, b = Probe("left", "a", (0,), 2), Probe.pair(0)
        run = fit(9, probes=[a, b])
        self.assertEqual(run.noise.observations, 0)
        self.assertIsNone(run.decide().repeat)
        nxt = run.observe(a, 0)
        self.assertEqual(run.budget, 9)
        self.assertEqual(nxt.budget, 7)
        self.assertIsNotNone(nxt.decide().repeat)
        end = nxt.observe(a, 1).observe(a, 0).observe(a, 0)
        self.assertEqual(end.noise.min_errors, 1)
        self.assertIsNone(end.decide().repeat)
        with self.assertRaises(ValueError):
            end.observe(a, 1)
        with self.assertRaises(ValueError):
            run.observe(b, 2)
        with self.assertRaises(ValueError):
            fit(probes=[a, Probe("left","a",(0,))])

    def test_agreement_disagreement_and_zero_risk(self):
        q = Probe.pair(0)
        run = fit(12, probes=[q])
        conflict = run
        for i in range(12):
            run = run.observe(q, 0)
            conflict = conflict.observe(q, i % 2)
        self.assertLess(run.noise.upper_rate, F(1, 2))
        self.assertEqual(run.noise.bound, 0)
        self.assertEqual(conflict.noise.upper_rate, F(1, 2))
        self.assertEqual(conflict.noise.bound, 6)
        z = UrHASA.online(left=Schema((0, 1), {"a": 1}), right=Schema((0, 1), {"b": 1}),
                          budget=12, risk=0)
        self.assertEqual(z.decide().action, "stop")
        for _ in range(12):
            z = z.observe(q, 0)
        self.assertEqual(z.noise.bound, 12)
        self.assertEqual(z.world_count, 32)

    def test_expected_allocation_and_coverage(self):
        m = fit()
        def check(x, seen):
            d = x.decide()
            self.assertLessEqual(d.new_cost + d.repeat_cost, x.budget)
            self.assertEqual(d.expected, max([d.stop]+[s for _, s in d.scores]))
            if d.action == "stop":
                self.assertEqual(d.new_cost + d.repeat_cost, 0)
                return (x.coverage, 0, 0)
            q = d.experiment
            self.assertEqual(d.action, "repeat" if q in seen else "new")
            kids = [x.observe(q, y) for y in (0, 1)]
            mass = [c._planner.stats(c._state)[0] for c in kids]
            self.assertEqual(sum(mass), x._planner.stats(x._state)[0])
            vals = [check(c, seen | {q}) for c in kids]
            avg = [F(sum(w*v[j] for w, v in zip(mass, vals)),sum(mass)) for j in range(3)]
            avg[1 if q in seen else 2] += q.cost
            self.assertEqual(tuple(avg), (d.expected, d.repeat_cost, d.new_cost))
            return tuple(avg)
        score, repeats, new = check(m, set())
        self.assertGreater(score, m.coverage)
        self.assertGreater(repeats, 0)
        self.assertGreater(new, 0)

    def test_no_history_labels_constants_and_limits(self):
        x = UrHASA.online(left=Schema(("lo", "hi"), {"k": 0}),
                           right=Schema((2, 3), {"r": 0}), budget=2, arities=(0,1))
        self.assertEqual(x.observe(Probe.pair("lo"), 2).noise.observations, 1)
        self.assertEqual(x.translate(0).target, 0)
        self.assertEqual(x.core(0), ())
        with self.assertRaises(ValueError):
            UrHASA.online(left=Schema(range(3), {"k":0}), right=Schema(range(2), {"r":0}), budget=2)
        with self.assertRaises(DiscoveryLimit):
            fit(65)
        with self.assertRaises(DiscoveryLimit):
            fit(3, limits=Limits(nodes=2)).decide()
        self.assertEqual(fit(0).decide().action, "stop")
        self.assertEqual(fit(1,probes=[]).decide().scores, ())


if __name__ == "__main__":
    unittest.main()
