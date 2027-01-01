"""Exhaustive finite tests and exact H-ASA graph round trips."""
import unittest
from fractions import Fraction
from itertools import product

from san.hasa import PolynomialGraphWorker, compile_polynomial, expand_polynomial
from san.hasa.urhasa import Language, Op, Untranslated, UrHASA, Writer, learn
from san.hasa.urhasa.arithmetic import ARITHMETIC, POLAR, BoundTerm, generators, graph_round_trip


NAND = Language.finite("nand", ("off", "on"), (
    Op("N", 2, lambda x, y: "off" if x == y == "on" else "on"),))


def truth_tables(n, indices):
    def op(i):
        def apply(*xs):
            j = sum(x << k for k, x in enumerate(xs))
            return (i >> j) & 1
        return Op(str(i), n, apply)
    return Language.finite("tables", (0, 1), map(op, indices))


class WriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = truth_tables(2, range(16))
        cls.bridge = UrHASA.fit(cls.tables, NAND, max_ops=5).require_total()

    def test_paid_edit_and_rewind(self):
        w = self.bridge.forward
        self.assertEqual(w.program.definitions, (("N", 0, 0),))
        self.assertEqual(len(w.rewind().missing), 1)
        self.assertLess(len(w.encode()), len(w.rewind().encode()))
        self.assertLess(w.history[1].folded_bits, w.history[0].bits)
        self.assertEqual(w.rewind().program, learn(self.tables, NAND, max_ops=5, rounds=0).program)
        self.assertEqual(w.encode(), learn(self.tables, NAND, max_ops=5).encode())

    def test_both_directions_on_all_nested_pairs(self):
        f, g = self.bridge.forward, self.bridge.backward
        for a, b in product(f.rules, repeat=2):
            t = (a, (b, 1, 0), 2)
            y = f.write(t)
            z = g.write(y)
            for row in product((0, 1), repeat=3):
                v = self.tables.evaluate(t, *row)
                self.assertEqual(NAND.evaluate(y, *row), v)
                self.assertEqual(self.tables.evaluate(z, *row), v)

    def test_second_generation_and_retention(self):
        source = truth_tables(3, range(256))
        w = learn(source, NAND, max_ops=3, rounds=2)
        self.assertEqual(len(w.program.definitions), 2)
        self.assertIn("@0", str(w.program.definitions[1]))
        for i in range(1, len(w.history)):
            a, b = w.rewind(i-1), w.rewind(i)
            self.assertTrue(set(b.missing) <= set(a.missing))
            self.assertLess(b.history[-1].folded_bits, len(a.encode()))
            self.assertEqual(Writer.decode(b.encode(), source, NAND).program, b.program)
        self.assertEqual(w.transfer(self.tables).program.definitions, w.program.definitions)

    def test_validation_choice_can_revert(self):
        w = self.bridge.forward
        # No need to transmit the NOT definition for a single native NAND.
        selected, scores = w.select(NAND, max_ops=1)
        self.assertEqual(selected, w.rewind())
        self.assertEqual(len(scores), len(w.history))
        self.assertEqual(selected.transfer(NAND).write(("N", 1, 0)), ("N", 1, 0))
        self.assertTrue(w.program.definitions)

    def test_native_reserve_never_loses_covered_rules(self):
        w = self.bridge.forward
        extra = truth_tables(3, range(256))
        for reserve in (0, 50, 300):
            guard = w.guarded_transfer(extra, max_ops=3, native_reserve=reserve, budget=300)
            baseline = learn(extra, NAND, max_ops=3, rounds=0, budget=reserve)
            self.assertTrue(set(guard.missing) <= set(baseline.missing))
            self.assertLessEqual(guard.history[-1].attempts, 300)
            self.assertEqual(Writer.decode(guard.encode(), extra, NAND).program, guard.program)
        with self.assertRaises(ValueError):
            w.guarded_transfer(extra, native_reserve=301, budget=300)

    def test_program_integrity(self):
        w = self.bridge.forward
        bits = w.encode()
        self.assertEqual(Writer.decode(bits, self.tables, NAND).encode(), bits)
        for damaged in (bits[:-1], bits+"0", "x", "010010111", ""):
            with self.assertRaises(ValueError):
                Writer.decode(damaged, self.tables, NAND)
        wrong = Language.finite("other", (0, 1), (Op("N", 2, min),))
        with self.assertRaises(ArithmeticError):
            Writer.decode(bits, self.tables, wrong)

    def test_missing_rule_and_budget(self):
        meet = Language.finite("meet", (0, 1), (Op("and", 2, min),))
        b = UrHASA.fit(NAND, meet)
        with self.assertRaises(Untranslated):
            b.require_total()
        with self.assertRaises(Untranslated):
            b.forward.write(("N", 0, 0))
        w = learn(self.tables, NAND, budget=0)
        self.assertTrue(w.history[0].exhausted)
        self.assertEqual(w.history[0].attempts, 0)
        self.assertEqual(w.write(("10", 0, 1)), 0)  # projection is free
        self.assertEqual(learn(self.tables, NAND, budget=7).history[-1].attempts, 7)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Language.finite("bad", (0, 1), (Op("outside", 1, lambda x: 2),))
        with self.assertRaises(ValueError):
            learn(ARITHMETIC, POLAR)
        with self.assertRaises(ValueError):
            learn(ARITHMETIC, NAND)
        with self.assertRaises(ValueError):
            learn(NAND, NAND, symbols=lambda n: (0, 1))
        for term in ((str(1), 1), ("bad", 0), -1, True):
            with self.assertRaises(ValueError):
                self.bridge.forward.write(term)
        with self.assertRaisesRegex(ValueError, "expansion"):
            self.bridge.forward.write(("6", 0, 1), limit=3)

    def test_nullary_and_arity_zero_ports(self):
        x = Language.finite("x", (0, 1), (Op("one", 0, lambda: 1),))
        y = Language.finite("y", (0, 1), (Op("z", 0, lambda: 0), *NAND.ops))
        w = learn(x, y)
        self.assertEqual(w.write(("one",)), ("N", ("z",), ("z",)))
        self.assertEqual(Writer.decode(w.encode(), x, y).program, w.program)


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge = UrHASA.fit(ARITHMETIC, POLAR, symbols=generators, max_ops=5,
                                budget=60000).require_total()

    def test_worker_output(self):
        result = PolynomialGraphWorker((2, 2)).write_graph(
            [[0, 0], [0, 1], [1, 0], [1, 1]], [0, 0, 3, 18])
        g = BoundTerm.from_graph(result.graph)
        p = g.translate(self.bridge.forward)
        restored = p.translate(self.bridge.backward).to_graph()
        self.assertEqual(expand_polynomial(restored), {(1, 0): 3, (1, 1): 15})

    def test_graph_recompilation(self):
        g = compile_polynomial({(1, 0): 3, (1, 1): 15})
        for _ in range(3):
            polar, again = graph_round_trip(g.graph, self.bridge)
            self.assertEqual(again.code, g.code)
            self.assertIn("square", str(polar.term))
            g = again

    def test_rational_constants_and_formal_codec(self):
        f, g = self.bridge.forward, self.bridge.backward
        for w in f, g:
            self.assertEqual(Writer.decode(w.encode(), w.source, w.target,
                                           symbols=generators).program, w.program)
        for p in ({(0,): Fraction(1, 3)}, {(2,): Fraction(-3, 5), (0,): 7}, {}):
            t = BoundTerm.from_graph(compile_polynomial(p, 1).graph)
            recovered = t.translate(f).translate(g).to_graph()
            self.assertEqual(expand_polynomial(recovered), p)


if __name__ == "__main__":
    unittest.main()
