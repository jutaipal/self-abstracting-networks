"""Correctness, invariance and artifact checks. No held-out data enters the solvers."""
import csv
import itertools
from pathlib import Path
import unittest
import numpy as np
import pilot
import solver
import probe


class Tests(unittest.TestCase):
    def setUp(self):
        self.gen = np.random.default_rng(560)

    def test_hit_equality(self):
        for length in (1, 2, 3, 4, 5, 6):
            for kind in ('commute', 'switch'):
                d = pilot.observed(self.gen, 13, solver.Model(1, 2, 0), kind, length)
                def table(fn):
                    r, w = fn(d, length)
                    return sorted(zip(r.tolist(), w.tolist()))
                self.assertEqual(table(solver.meet), table(solver.exhaustive))

    def test_false_reversal(self):
        d = pilot.observed(self.gen, 9, solver.Model(1), 'merge', 4)
        with self.assertRaises(ValueError):
            solver.meet(d, 4)

    def test_all_pairs_and_no_pairs(self):
        # All prefixes and suffixes collide. Counting only unique midpoints loses votes.
        graph = np.tile(np.arange(4)[None, :, None], (2, 1, 3))
        d = solver.Data(graph, np.array([1, 2]), np.zeros((2, 1), bool), np.array([1, 3]))
        row, word = solver.meet(d, 4)
        self.assertEqual(row.sum(), 0)
        np.testing.assert_array_equal(np.sort(word), np.arange(81))
        d = solver.Data(graph, d.start, d.flags, np.array([0, 3]))
        self.assertEqual(len(solver.meet(d, 4)[0]), 0)

    def test_node_permutation(self):
        d = pilot.observed(self.gen, 28, solver.Model(4, 44, 1), 'switch', 4)
        p = self.gen.permutation(pilot.V)
        other = solver.Data(p[d.graph[:, np.argsort(p)]], p[d.start], d.flags, p[d.y])
        for a in (d, other):
            np.testing.assert_array_equal(
                solver.score_hits(a, *solver.meet(a, 4), 256),
                solver.score_hits(d, *solver.exhaustive(d, 4), 256))

    def test_group_maximum(self):
        d = pilot.observed(self.gen, 18, solver.Model(2, 13, 2), 'switch', 2)
        h = solver.score_hits(d, *solver.meet(d, 2), 16)
        for f in range(pilot.F):
            joint = max((pilot.truth(solver.Model(a,b,f),d.graph,d.start,d.flags,2)==d.y).sum()
                        for a,b in itertools.product(range(16),repeat=2))
            self.assertEqual(joint, max(h[:,0]-h[:,f+1])+max(h[:,f+1]))

    def test_missing_order(self):
        g, start, flags = pilot.graph_data(self.gen, 42, 'commute')
        self.assertFalse(probe.order_score(g,start).any())
        a, b = solver.Model(1), solver.Model(4)  # 01 versus 10
        np.testing.assert_array_equal(pilot.truth(a,g,start,flags,2), pilot.truth(b,g,start,flags,2))

    def test_artifacts(self):
        root = Path(__file__).resolve().parent
        with (root/'pilot.tsv').open() as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        self.assertEqual(len(rows), 288)
        runs = {(r['kind'],r['length'],r['seed'],r['method']):r for r in rows}
        self.assertEqual(len(runs), 288)
        for key,r in runs.items():
            if key[-1] == 'full':
                b = runs[(*key[:-1], 'meet')]
                self.assertTrue(all(r[k]==b[k] for k in r if k not in ('ms','method')))
        with (root/'probe.tsv').open() as f:
            items = list(csv.DictReader(f, delimiter='\t'))
        self.assertEqual(len(items), 96)
        self.assertTrue(all(int(r['queries'])==(0 if r['method']=='none' else 2) for r in items))


if __name__=='__main__':
    unittest.main()
