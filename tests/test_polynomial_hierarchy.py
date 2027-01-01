"""Round-trip checks on actual SAN arithmetic nodes and H-ASA."""
import unittest
from dataclasses import replace
from itertools import product

import numpy as np

from san.hasa import (
    HASAOrchestrator, MissionSpec, PolynomialGraphWorker,
    analyse_subgraphs, compile_polynomial, decode_hierarchy, decode_written,
    expand_polynomial, extract_subgraph,
)
from benchmarks.polynomial_graph.hierarchy.cases import example


class HierarchyTests(unittest.TestCase):
    def test_pg02_paid_body_reordering(self):
        p = {tuple(j if k == i else 0 for k in range(4)): v
             for j,v in [(1,4),(2,4),(6,2)] for i in range(4)}
        kwargs = dict(max_orders=1, search_splits=False, language="learn")
        first = compile_polynomial(p, **kwargs)
        self.assertEqual(first.chosen.bits, 171)
        self.assertEqual(first.code, compile_polynomial(first.graph, **kwargs).code)

    def test_pg02_constant_and_shifted_recompile(self):
        p = {(1, 0): 3, (1, 1): 15}
        for language in ("core", "learn"):
            g = p
            seen = {}
            for w in (1, 1, 1, .125, 1, .125, .125, 1):
                r = compile_polynomial(g, language=language, graph_weight=w)
                self.assertEqual(seen.setdefault(w, r.code), r.code)
                self.assertEqual(r.chosen.bits, 69 if w == 1 else 74)
                g = decode_written(r.code, language)
                self.assertEqual(expand_polynomial(g), p)
            self.assertNotEqual(seen[1], seen[.125])

    def test_rollback_and_charged_size(self):
        g = example(72101, "nested")
        cat = analyse_subgraphs(g)
        f, restored = cat.convert()
        self.assertEqual(f.depth, 2)
        self.assertEqual(len(f.inspect()), 3)
        self.assertEqual(f.body_bits, (104, 56))
        self.assertEqual(f.bits, 290)
        self.assertLess(f.bits, cat.select(max_depth=1).bits)
        self.assertEqual(expand_polynomial(g), expand_polynomial(restored))
        self.assertEqual(f.code, analyse_subgraphs(restored).select().code)
        sizes = [cat.select(definition_weight=w).definition_bits for w in (0, 1, 4, 8, 16)]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        with self.assertRaises(ValueError):
            cat.convert(definition_weight=0, max_bits=f.bits-1)
        for bad in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                cat.select(definition_weight=bad)
        with self.assertRaises(ValueError):
            cat.select(graph_weight=0, math_weight=0)

    def test_backwards_calls_and_wire_format(self):
        f = analyse_subgraphs(example(72103, "nested")).select()
        for bits in (f.code+"0", "111110", "", "001201", "10", "1101"):
            with self.assertRaises(ValueError):
                decode_hierarchy(bits)
        for i in range(len(f.code)):
            with self.assertRaises(ValueError):
                decode_hierarchy(f.code[:i])
        for block in f.inspect():
            for op, args, var, _ in block["instructions"]:
                if op == "call":
                    self.assertLess(var, block["block"])
                    self.assertEqual(len(args), f.inspect()[var]["arity"])

    def test_equivalent_reversed_operands(self):
        g = example(72104, "flat")
        rev = replace(g, nodes=[replace(n, inputs=n.inputs[::-1]) for n in g.nodes])
        self.assertEqual(analyse_subgraphs(g).select().code, analyse_subgraphs(rev).select().code)

    def test_boundary_and_opaque_neighbour(self):
        g = example(72101, "none")  # node 6 is x_i*x_j, 7 is node 6 + x_k
        part = extract_subgraph(g, 6, ports=(1, 0))
        self.assertEqual(expand_polynomial(part), {(1, 1): 1})
        with self.assertRaises(ValueError):
            extract_subgraph(g, 6, ports=(0,))
        with self.assertRaises(ValueError):
            extract_subgraph(g, 6, ports=(1, 1))
        with self.assertRaises(ValueError):
            extract_subgraph(g, 6, ports=(1, 0, 3))
        g.nodes[6] = replace(g.nodes[6], op="sin", inputs=(0,))
        with self.assertRaises(ValueError):
            analyse_subgraphs(g)
        cat = analyse_subgraphs(g, root=7, ports=(6, 2))
        self.assertEqual(expand_polynomial(cat.source), {(1,0):1, (0,1):1})

    def test_all_forms_with_one_aliased_pair(self):
        g = example(72105, "flat")
        g.nodes[6] = replace(g.nodes[6], inputs=(0,0))
        cat = analyse_subgraphs(g)
        for f in cat.forms:
            self.assertEqual(f.price(), len(f.code))
            self.assertEqual(decode_hierarchy(f.code).nodes, cat.source.nodes)
            self.assertEqual(expand_polynomial(decode_hierarchy(f.code)), expand_polynomial(g))

    def test_temperature_and_sampling(self):
        g = example(72101, "flat")
        kw = dict(language="hierarchy", temperature=100, sample_seed=87, max_bits=300)
        a = compile_polynomial(g, **kw)
        b = compile_polynomial(g, **kw)
        self.assertEqual(a.code, b.code)
        self.assertAlmostEqual(sum(a.probabilities.values()), 1)
        self.assertEqual(expand_polynomial(a.graph), expand_polynomial(g))
        self.assertTrue(all(len(c) <= 300 for c in a.probabilities))
        with self.assertRaises(ValueError):
            compile_polynomial(g, language="hierarchy", tolerance=1)

    def test_hasa_from_values(self):
        X = np.asarray(list(product(range(4), repeat=2)))
        def target(a):
            return (a**3).sum(axis=1)
        rng = np.random.default_rng(72513)
        S = rng.uniform(-2, 2, (72,2))
        C = rng.uniform(-3, 3, (124,2))
        worker = PolynomialGraphWorker((4,4), language="hierarchy", graph_weight=8)
        h = HASAOrchestrator(MissionSpec("hierarchy", "exact graph"), asa_worker=worker,
                             X_train=X, y_train=target(X), X_screen=S, y_screen=target(S),
                             X_confirm=C, y_confirm=target(C))
        ev = h.run(max_cycles=1).evaluations[0]
        self.assertTrue(ev.accepted)
        self.assertEqual(ev.struct_bits_delta, len(worker.last_compilation.code))
        self.assertGreater(worker.last_compilation.chosen.calls, 0)
        self.assertEqual(expand_polynomial(decode_hierarchy(ev.provenance["code"])),
                         {(0,3):1, (3,0):1})


if __name__ == "__main__":
    unittest.main()
