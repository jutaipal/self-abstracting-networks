"""Regression and falsification tests for exact polynomial projection."""
import unittest
from dataclasses import replace
from fractions import Fraction as Q
from itertools import product

import numpy as np

from san.hasa import UniversalMathGraphProjector, project_graph_to_math
from san.hasa.polynomial_graph import (
    compile_polynomial, decode_program, encode_program, expand_polynomial, interpolate_grid,
)


class PolynomialTests(unittest.TestCase):
    def test_grid_reconstruction(self):
        points = product(range(4), range(1), range(3))
        p = interpolate_grid((4, 1, 3), (Q(x**3*y, 7) - y*y for x, _, y in points))
        self.assertEqual(p, {(3, 0, 1): Q(1, 7), (0, 0, 2): -1})
        result = compile_polynomial(p)
        self.assertEqual(expand_polynomial(result.graph), p)
        self.assertEqual(set(result.ranks), {(0,)})

    def test_nonidentification(self):
        def hidden(x):
            return x + x*(x-1)*(x-2)
        p = interpolate_grid((3,), map(hidden, range(3)))
        self.assertEqual(p, {(1,): 1})
        self.assertEqual(hidden(3), 9)
        self.assertEqual(compile_polynomial(p).graph.eval_batch([[3]])[0], 3)

    def test_every_signed_two_by_two(self):
        keys = list(product(range(2), repeat=2))
        for values in product((-1, 0, 1), repeat=4):
            a, b, c, d = values
            truth = {k: v for k, v in zip(keys, values) if v}
            result = compile_polynomial(dict(zip(keys, values)))
            if (b or d) and (c or d):
                self.assertEqual(result.ranks[(0,)], 1 + int(a*d != b*c))
            for method, bits in result.codes_by_method.items():
                g = decode_program(bits)
                self.assertEqual(encode_program(g), bits)
                self.assertEqual(len(bits), result.best_by_method[method].bits)
                self.assertEqual(expand_polynomial(g), truth)
                self.assertTrue(g.max_graph_degree_ok())

    def test_random_rectangular_matrices(self):
        rng = np.random.default_rng(21907)
        for u, v in [(3, 4), (5, 3), (4, 4)]:
            for rank in range(1, min(u, v)+1):
                left = rng.integers(-3, 4, (u, rank))
                right = rng.integers(-3, 4, (rank, v))
                left[:rank] = right[:, :rank] = np.eye(rank, dtype=int)
                left[-1, -1] = right[-1, -1] = 1
                p = dict(np.ndenumerate(left @ right))
                r = compile_polynomial(p)
                self.assertEqual(r.ranks[(0,)], rank)
                self.assertEqual(r.code, compile_polynomial(dict(reversed(list(p.items())))).code)
                self.assertEqual(expand_polynomial(r.graph), {k: v for k, v in p.items() if v})

    def test_recompile_projector(self):
        X = np.arange(24, dtype=float).reshape(-1, 1)
        source = UniversalMathGraphProjector().project_math_to_graph(
            lambda a: 2*a[:, 0]-3, X, er_schedule=(0.001,)).graph
        code = encode_program(source)
        result = compile_polynomial(source)
        self.assertEqual(encode_program(source), code)
        self.assertLessEqual(len(result.code), len(code))
        self.assertEqual(expand_polynomial(result.graph), {(1,): 2, (0,): -3})
        evaluate, expr = project_graph_to_math(result.graph)
        self.assertIn("x0", expr)
        np.testing.assert_array_equal(evaluate(X), source.eval_batch(X))
        self.assertEqual(compile_polynomial(result.graph).code, result.code)

    def test_zero_constant_and_powers(self):
        for p in [{}, {(0,): Q(-42, 5)}, {(63,): -1}, {(2,): Q(0)}]:
            r = compile_polynomial(p, 1)
            self.assertEqual(expand_polynomial(r.graph), {k: v for k, v in p.items() if v})
        self.assertEqual(compile_polynomial({(0,): 1}, tolerance=1).chosen.bound, 1)

    def test_box_only_and_boundary(self):
        p = {(i, j): 1 for i, j in product(range(4), repeat=2)}
        delta = Q(1, 1024)
        p[3, 3] += delta
        tight = compile_polynomial(p, tolerance=delta/2)
        self.assertEqual(expand_polynomial(tight.graph), p)
        at = compile_polynomial(p, tolerance=delta)
        self.assertEqual(at.chosen.method, "truncate")
        self.assertEqual(at.chosen.bound, delta)
        self.assertLess(len(at.code), len(tight.code))
        diff = p[3, 3] - expand_polynomial(at.graph)[3, 3]
        self.assertEqual(diff, delta)
        self.assertGreater(diff * 2**6, delta)  # at (2, 2)

    def test_invalid_input(self):
        for p in [{(-1,): 1}, {(1, 1): 1, (0,): 2}, {(1,): 0.1}, {(1.2,): 1}]:
            with self.assertRaises((ValueError, TypeError)):
                compile_polynomial(p)
        for vals in [[0], [0, 1, 2], [0.0, 1.0]]:
            with self.assertRaises((TypeError, ValueError)):
                interpolate_grid((2,), vals)
        with self.assertRaises(ValueError):
            compile_polynomial({(1,): 1}, tolerance=-1)
        with self.assertRaises(ValueError):
            compile_polynomial({(1,)*7: 1})

    def test_wire_failures(self):
        r = compile_polynomial({(2,): Q(-5, 3)})
        for k in range(len(r.code)):
            with self.assertRaises(ValueError):
                decode_program(r.code[:k])
        for bad in [r.code+"0", "abc", "11111", "11010", "110011010"]:
            with self.assertRaises(ValueError):
                decode_program(bad)
        for node in [replace(r.graph.nodes[0], op="sin", inputs=(0,)),
                     replace(r.graph.nodes[0], op="square", inputs=(0,))]:
            with self.assertRaises(ValueError):
                compile_polynomial(replace(r.graph, nodes=[node]))
        with self.assertRaises(ValueError):
            compile_polynomial(replace(r.graph, kind="universal_bd_table"))


if __name__ == "__main__":
    unittest.main()
