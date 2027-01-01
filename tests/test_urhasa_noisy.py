"""Small witnesses for simultaneous semantics and adversarial request planning."""
from fractions import Fraction
from itertools import product
import unittest

from san.hasa.urhasa import (DiscoveryLimit, Inconsistent, Limits, Probe, Schema,
                             Untranslated, UrHASA)


def unary(name, table):
    return [(name, (x,), y) for x, y in enumerate(table)]


def gate(name, mask):
    return [(name, x, (mask >> i) & 1) for i, x in enumerate(product(range(2), repeat=2))]


def panel(error=0):
    return UrHASA.noisy(gate("a", 7)[1:]*2, gate("b", 1)*2,
                         left=Schema(range(2), {"a": 2}), right=Schema(range(2), {"b": 2}),
                         noise=1, error=error, arities=(2,))


class RobustTests(unittest.TestCase):
    def test_exact_compatibility_and_hidden_mapping(self):
        a, b = unary("a", (1,2,3,0)), unary("b", (3,0,1,2))
        old = UrHASA.discover(a, b)
        m = UrHASA.noisy(a, b, left=Schema(range(4), {"a": 1}),
                         right=Schema(range(4), {"b": 1}), require_bridge=True)
        self.assertEqual(m.world_count, len(old.forward.correspondences))
        self.assertEqual(len(m.core()), len(old.forward.core(1)))
        self.assertEqual(m.translate(("a", ("a", 0))).target, ("b", ("b", 0)))
        self.assertEqual(m.plan(2).guaranteed, m.task_count)
        with self.assertRaises(Untranslated):
            m.translate(("a", 0))

    def test_missing_entire_operation_and_constants(self):
        s = Schema(("x","y"), {"k": 0})
        m = UrHASA.noisy([], [], left=s, right=s, arities=(0,1))
        self.assertEqual(m.world_count, 8)
        self.assertEqual(m.core(0), ())
        self.assertEqual(m.translate(0).target, 0)
        m = m.observe(Probe("left", "k", ()), "x").observe(Probe("right", "k", ()), "y")
        m = m.observe(Probe.pair("x"), "y")
        self.assertEqual(m.translate(("k",)).target, ("k",))

    def test_incompatible_languages_need_not_be_discarded(self):
        s = Schema(range(2), {"f": 1})
        a, b = unary("f", (0,1)), unary("f", (1,0))
        m = UrHASA.noisy(a, b, left=s, right=s)
        self.assertEqual(m.coverage, 2)
        self.assertEqual(m.task_count, 3)
        with self.assertRaises(Inconsistent):
            UrHASA.noisy(a, b, left=s, right=s, require_bridge=True)

    def test_no_clairvoyant_word_per_completion(self):
        s = Schema(range(2), {"f": 1})
        m = UrHASA.noisy([], unary("f", (1,0)), left=s, right=s,
                         anchors=[(0,0)], require_bridge=False)
        with self.assertRaises(Untranslated):
            m.translate(("f", 0))
        for v in [0,1]:
            child = m.observe(Probe("left","f",(0,)), v).observe(Probe("left","f",(1,)), 1-v)
            self.assertEqual(child.translate(("f", 0)).target, ("f", 0) if v else 0)

    def test_noise_can_be_corrected_by_repeating(self):
        m = panel()
        paired = Probe.pair(0)
        one = m.observe(paired, 1)
        self.assertEqual(m.world_count, one.world_count)
        self.assertEqual(one.observe(paired, 1).world_count, 2)
        self.assertEqual(one.observe(paired, 0).world_count, 4)
        with self.assertRaises(Inconsistent):
            one.observe(paired,1).observe(paired,0).observe(paired,0)
        self.assertEqual(m.coverage, 4)
        self.assertEqual(m.world_count, 4)

    def test_approximation_is_checked_on_whole_term(self):
        s = Schema(range(3), {"f":1, "g":1})
        a = unary("f", (2,1,2)) + unary("g", (0,2,2))
        b = unary("h", (0,1,2))
        m = UrHASA.noisy(a, b, left=s, right=Schema(range(3), {"h":1}), error=Fraction(1,3))
        self.assertEqual(m.translate(("f",0)).worst_error, Fraction(1,3))
        self.assertEqual(m.translate(("g",0)).target, 0)
        with self.assertRaises(Untranslated):
            m.translate(("g",("f",0)))

    def test_fixed_workload_and_rational_threshold(self):
        m = panel("1/4")
        self.assertEqual(m.task_count, 80)
        self.assertEqual(m.coverage, 22)
        self.assertEqual(panel("0.249999").coverage, 4)
        self.assertEqual(panel(1).coverage, m.task_count)
        self.assertEqual(m.plan(2).guaranteed, 30)
        c = m.observe(Probe("left","a",(0,0)), 1)
        self.assertEqual(m.task_count, c.task_count)
        self.assertGreaterEqual(c.coverage, m.coverage)

    def test_affordable_plans_and_all_branches(self):
        m = panel()
        probes = (Probe("left","a",(0,0)), Probe.pair(0, cost=2))
        def replay(lab, p, money):
            if p.experiment is None:
                self.assertEqual(p.guaranteed, lab.coverage)
                return lab.coverage
            self.assertLessEqual(p.experiment.cost, money)
            scores = []
            for y, node in p.branches:
                self.assertEqual(p.after(y), node)
                scores.append(replay(lab.observe(p.experiment,y), node, money-p.experiment.cost))
            self.assertEqual(min(scores), p.guaranteed)
            return min(scores)
        for b in range(7):
            p = m.plan(b, probes)
            self.assertLessEqual(p.worst_cost, b)
            replay(m, p, b)
        self.assertIsNone(m.plan(2, [probes[1]]).experiment)
        self.assertEqual(m.plan(0).guaranteed, m.coverage)

    def test_no_silent_truncation(self):
        s = Schema(range(2), {"a":1})
        with self.assertRaises(DiscoveryLimit):
            UrHASA.noisy([], [], left=s, right=s, limits=Limits(permutations=2))
        with self.assertRaises(Inconsistent):
            UrHASA.noisy([("a",(1,),0),("a",(1,),1)], [], left=s, right=s)
        with self.assertRaises(ValueError):
            panel("3/2")
        with self.assertRaises(ValueError):
            panel().plan(-1)
        with self.assertRaises(ValueError):
            panel().observe(Probe.pair(0), 2)
        with self.assertRaises(ValueError):
            Probe.pair(0, cost=0)


if __name__ == "__main__":
    unittest.main()
