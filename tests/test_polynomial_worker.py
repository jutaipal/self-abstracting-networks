import unittest
from itertools import product

import numpy as np

from san.hasa import (
    HASAOrchestrator, MissionSpec, PolynomialGraphWorker, compile_polynomial,
    decode_written, expand_polynomial,
)
from san.hasa.polynomial_library import decode_library, library_options


class WeightedGraphTests(unittest.TestCase):
    p = {(1, 0): 3, (1, 1): 15}

    def test_price_crossover_and_hard_budget(self):
        cheap_links = compile_polynomial(self.p, language="learn", graph_weight=0.125)
        neutral = compile_polynomial(self.p, language="learn")
        self.assertEqual((len(cheap_links.code), len(neutral.code)), (74, 69))
        for r in (cheap_links, neutral):
            self.assertEqual(r.chosen.graph_bits + r.chosen.math_bits, len(r.code))
            self.assertEqual(expand_polynomial(r.graph), self.p)
        constrained = compile_polynomial(self.p, language="learn", graph_weight=0.125, max_bits=69)
        self.assertEqual(constrained.code, neutral.code)
        with self.assertRaises(ValueError):
            compile_polynomial(self.p, language="learn", max_bits=68, graph_weight=0)
        for kwargs in (dict(temperature=-1), dict(sample_seed=2), dict(graph_weight=-0.1),
                       dict(graph_weight=0, math_weight=0), dict(math_weight=float("nan")),
                       dict(graph_weight=float("inf")), dict(language="alien")):
            with self.assertRaises(ValueError):
                compile_polynomial(self.p, **kwargs)

    def test_soft_law_and_gradient(self):
        def price(w):
            return compile_polynomial(self.p, graph_weight=w, temperature=3, language="learn")
        r = price(1)
        self.assertAlmostEqual(sum(r.probabilities.values()), 1)
        self.assertLess(len(r.probabilities), r.candidates)
        self.assertGreater(len(r.probabilities), 1)
        for code in r.probabilities:
            self.assertEqual(expand_polynomial(decode_written(code, r.language)), self.p)
        step = 1e-4
        slope = (price(1+step).expected_graph_bits-price(1-step).expected_graph_bits)/(2*step)
        self.assertLess(slope, 0)
        # Here no macro is selected, so the marker accounts for the extra wiring bit.
        from san.hasa.polynomial_codec import program_parts
        variance = sum(prob * (1+program_parts(decode_library(code))[1]-r.expected_graph_bits)**2
                       for code, prob in r.probabilities.items())
        self.assertAlmostEqual(slope, -np.log(2)*variance/3, places=6)
        draws = [compile_polynomial(self.p, language="learn", temperature=3, sample_seed=s).code
                 for s in (42, 42, 55, 91, 11)]
        self.assertEqual(draws[0], draws[1])
        self.assertGreater(len(set(draws)), 1)

    def test_definition_priced_once(self):
        p = {(0, 7): 1, (7, 0): 1, (0, 4): 5, (4, 0): 5, (2, 0): 3, (0, 2): 3}
        w = compile_polynomial(p, language="learn", search_splits=False, max_orders=1)
        self.assertEqual((w.chosen.calls, w.chosen.definition_bits, len(w.code)), (2, 85, 120))
        self.assertEqual(expand_polynomial(decode_library(w.code)), p)
        for bits in [w.code[:-1], w.code+"0", "2", "1"]:
            with self.assertRaises(ValueError):
                decode_library(bits)

    def test_unary_must_not_match_distinct_ports(self):
        # PG-01. The anonymous trees of x*x and x*y agree, their bindings differ.
        p = {(0, 1, 1, 2): 3, (1, 2, 2, 0): 3,
             (2, 0, 0, 2): -2, (2, 1, 2, 0): 3}
        result = compile_polynomial(p, language="learn")
        self.assertEqual(expand_polynomial(result.graph), p)
        base = compile_polynomial({(2,0):1, (0,2):1, (1,1):1}, language="core")
        for bits, g, m, _, calls in library_options(base.graph):
            self.assertEqual(g+m, len(bits))
            self.assertIn(calls, (0,2))
            self.assertEqual(expand_polynomial(decode_library(bits)), expand_polynomial(base.graph))

    def test_train_only_and_gate(self):
        rng = np.random.default_rng(8129)
        X = np.array(list(product(range(2), repeat=2)))
        y = X[:,0]*(3+15*X[:,1])
        S, C = rng.random((64, 2)), rng.random((128, 2))
        fn = lambda x: x[:,0]*(3+15*x[:,1])
        worker = PolynomialGraphWorker((2,2), graph_weight=0.125)
        first = worker.run(X, y, S, fn(S), C, cycle_idx=1)
        second = worker.run(X[::-1], y[::-1], S, -fn(S), C*7, cycle_idx=2)
        self.assertEqual(first.provenance["code"], second.provenance["code"])
        worker.last_compilation.graph.nodes.clear()
        np.testing.assert_allclose(second.predictor_fn(C), fn(C))
        h = HASAOrchestrator(MissionSpec("audit", "write graph"), asa_worker=worker,
                             X_train=X, y_train=y, X_screen=S, y_screen=fn(S),
                             X_confirm=C, y_confirm=fn(C))
        ev = h.run(max_cycles=1).evaluations[0]
        self.assertTrue(ev.accepted)
        self.assertEqual(ev.struct_bits_delta, 74)
        self.assertEqual(ev.provenance["search_score"], 42.5)

    def test_bad_grids(self):
        w = PolynomialGraphWorker((2,))
        for X, y in [([[0],[0]], [3,4]), ([[1],[2]], [3,4]), ([[0]], [4]),
                     ([[0],[1]], [2,0.5]), ([[0],[1]], [0,2**53])]:
            with self.assertRaises(ValueError):
                w.write_graph(X, y)


if __name__ == "__main__":
    unittest.main()
