"""Regression tests for exact common-language discovery without paired symbols."""
from itertools import product
import unittest

from san.hasa.urhasa import DiscoveryLimit, Inconsistent, Limits, Untranslated, UrHASA
from benchmarks.urhasa.theory.check import candidates, powers, transport


def unary(name, table):
    return [(name, (x,), y) for x, y in enumerate(table)]


def rotation(n):
    return unary("a", [(i+1) % n for i in range(n)])


class DiscoveryTests(unittest.TestCase):
    def test_every_three_value_unary_pair(self):
        tables = list(product(range(3), repeat=3))
        for a, b in product(tables, repeat=2):
            expected = candidates(a, b)
            left, right = unary("f", a), unary("g", b)
            if not expected:
                with self.assertRaises(Inconsistent):
                    UrHASA.discover(left, right)
                continue
            fit = UrHASA.discover(left, right, left_values=range(3), right_values=range(3))
            self.assertEqual(set(fit.forward.correspondences), set(expected))
            common = {t for t in powers(a) if len({transport(t, p) for p in expected}) == 1}
            self.assertEqual({entry.source_table for entry in fit.forward.core(1)}, common)

    def test_unknown_order_and_implicit_identity(self):
        left = [("next", (a,), b) for a, b in zip("abcd", "bcda")]
        right = [("k", (a,), b) for a, b in zip("prqs", "rqsp")][::-1]
        w = UrHASA.discover(left, right).forward
        self.assertEqual(len(w.correspondences), 8)
        self.assertEqual(len(w.core(1)), 2)
        self.assertEqual(w.write(("next", ("next", 0))), ("k", ("k", 0)))
        ambiguous = w.translate(("next", 0))
        self.assertEqual(ambiguous.status, "ambiguous")
        self.assertNotEqual(*ambiguous.witness.outputs)
        self.assertNotEqual(*ambiguous.witness.maps)
        with self.assertRaises(Untranslated):
            w.write(("next", 0))

    def test_bottom_up_can_recover_at_parent(self):
        w = UrHASA.discover(rotation(6), rotation(6)).forward
        t = ("a", ("a", ("a", 0)))
        self.assertEqual(w.translate(t, order="primitive").status, "unresolved")
        self.assertEqual(w.translate(t, order="bottom", checks=1).status, "budget")
        self.assertEqual(w.write(t, checks=1), w.write(t, order="bottom"))
        self.assertEqual(w.translate(t, checks=0).status, "budget")
        self.assertEqual(w.translate(t, order="guess").status, "guessed")

    def test_minimum_query_batch_and_persistent_evidence(self):
        t = unary("step", (1, 2, 0, 3, 4))
        pair = UrHASA.discover(t, t)
        self.assertEqual(len(pair.forward.correspondences), 12)
        xs = pair.forward.questions({0: 12, 1: 2, 2: 3, 3: 1, 4: 1})
        self.assertEqual(set(xs), {1, 2})
        refined = pair.observe([(x, x) for x in xs])
        self.assertEqual(len(refined.forward.correspondences), 2)
        self.assertEqual(refined.forward.questions(), ())
        self.assertEqual(refined.forward.write(("step", 0)), ("step", 0))
        self.assertIsNone(pair.forward.rules["step"])
        self.assertEqual(len(pair.forward.core(1)), 1)

    def test_nullary_closure_and_mixed_ports(self):
        a = [("z", (), 0)] + unary("flip", (1, 0))
        b = [("u", (), 1)] + unary("turn", (1, 0))
        pair = UrHASA.discover(a, b)
        self.assertEqual(pair.forward.core(0), ())
        known = pair.observe([(0, 0)])
        self.assertEqual(len(known.forward.core(0)), 2)
        self.assertEqual(known.forward.write(("z",)), ("turn", ("u",)))
        self.assertEqual(known.forward.write(("flip", 4)), ("turn", 4))

    def test_two_way_condition_and_no_vacuous_identification(self):
        with self.assertRaises(Inconsistent):
            UrHASA.discover(unary("id", (0, 1)), unary("flip", (1, 0)))
        with self.assertRaises(Inconsistent):
            UrHASA.discover(rotation(4), rotation(4), anchors=[(0, 0), (1, 2)])
        with self.assertRaises(Inconsistent):
            UrHASA.discover(rotation(4), rotation(4), anchors=[(1, 0), (2, 0)])
        with self.assertRaises(ValueError):
            UrHASA.discover(rotation(4)[:-1], rotation(4))
        with self.assertRaises(Inconsistent):
            UrHASA.discover(rotation(4)+[("a", (1,), 1)], rotation(4))
        with self.assertRaises(ValueError):
            UrHASA.discover(rotation(3), rotation(3), left_values=range(4))

    def test_do_not_declare_a_truncated_catalogue_maximal(self):
        with self.assertRaises(DiscoveryLimit):
            UrHASA.discover(rotation(4), rotation(4), limits=Limits(permutations=23))
        with self.assertRaises(DiscoveryLimit):
            UrHASA.discover(rotation(4), rotation(4), limits=Limits(applications=3))
        nand = [("n", (x, y), 1-x*y) for x, y in product(range(2), repeat=2)]
        w = UrHASA.discover(nand, nand, limits=Limits(applications=256)).forward
        with self.assertRaises(DiscoveryLimit):
            w.core(3)
        self.assertEqual(len(w.core(2)), 4)

    def test_nontrivial_binary_cancellation(self):
        nand = [("n", (x, y), 1-x*y) for x, y in product(range(2), repeat=2)]
        nor = [("r", (x, y), 1-max(x, y)) for x, y in product(range(2), repeat=2)]
        w = UrHASA.discover(nand, nor).forward
        self.assertIsNone(w.rules["n"])
        self.assertEqual(w.write(("n", 0, 0)), ("r", 0, 0))
        self.assertEqual(w.translate(("n", 0, 1)).status, "ambiguous")
        self.assertEqual(len(w.core(3)), 16)


if __name__ == "__main__":
    unittest.main()
