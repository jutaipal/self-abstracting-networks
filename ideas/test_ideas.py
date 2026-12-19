"""From ideas/ run OPENBLAS_NUM_THREADS=1 python -m unittest -v test_ideas."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import compose
import connectome
import layer
import pool


class Checks(unittest.TestCase):
    def test_rectangles_and_swaps(self):
        a = np.zeros((10, 10), bool)
        a[:2, 2:5] = True
        a[5, 6] = a[6, 5] = a[7, 8] = a[9, 1] = True
        self.assertEqual(connectome.counts(a), (1, 3))
        for fixed in (True, False):
            b, n = connectome.rewire(a, np.random.default_rng(9), fixed)
            self.assertGreater(n, 0)
            assert_array_equal(a.sum(0), b.sum(0))
            assert_array_equal(a.sum(1), b.sum(1))
            if fixed:
                assert_array_equal(a & a.T, b & b.T)

    def test_balanced_and_inconsistent(self):
        w = np.array([[2., -4., 0.], [-1., 2., 0.], [0., 0., .01], [0., 0., 0.]])
        assert_allclose(layer.cube(w), w, atol=1e-14)
        bad = np.array([[1., 1.], [1., -1.]])
        s, _, _ = layer.normalise(bad)
        for _ in range(4):
            s = s @ s.T @ s
        self.assertLess(np.linalg.norm(s), 1e-10)

    def test_overlapping_signed_quotient(self):
        # Both concepts use the first and second outputs.
        w = np.array([[1., 1., 0.], [-2., -2., 0.], [1., -1., 1.], [3., -3., 3.]])
        se = np.full((4, 1), .01)
        p = pool.routing(pool.similarity(w, se), .3)
        assert_allclose(p @ p, p)
        pred, h, scale, e = pool.pool(w, se, p, exceptions=False)
        assert_allclose(w, pred)
        model = pool.compile_layer(h, scale, e)
        self.assertEqual(len(model[2]), 2)
        x = np.random.default_rng(0).normal(size=(23, 4))
        assert_allclose(pool.forward(x, model), x @ w, atol=1e-13)

    def test_compilation_with_overrides(self):
        w, val, se, *_ = layer.make(55, 'overlap')
        p = pool.routing(pool.similarity(w, se), .3)
        pred, h, scale, e = pool.pool(w, se, p)
        self.assertTrue(e.any())
        x = np.random.default_rng(409).normal(size=(5, len(w)))
        assert_allclose(pool.forward(x, pool.compile_layer(h, scale, e)), x @ pred, atol=1e-12)

    def test_identity_fallback(self):
        w, val, se, *_ = layer.make(15, 'scrambled')
        pred = next(g for g, rank, z, _ in compose.candidates(w, se, np.zeros_like(w))
                    if rank == len(w) and z == 0)
        assert_allclose(w, pred)

    def test_cover_gain(self):
        rng = np.random.default_rng(99)
        w, y = rng.normal(size=(2, 12, 8))
        q, _ = np.linalg.qr(rng.normal(size=(8, 5)))
        model = (w @ q[:, :4]) @ q[:, :4].T
        d = np.outer(w @ q[:, 4], q[:, 4])
        gain = ((y - model)**2).sum() - ((y - model - d)**2).sum()
        assert_allclose(gain, 2 * (y * d).sum() - (d**2).sum(), atol=1e-12)
        assert_allclose((d * model).sum(), 0, atol=1e-12)

    def test_record_counts(self):
        for file, total in [('graphs', 390), ('layer', 660), ('pool', 1100), ('compose', 900)]:
            with (layer.HERE / (file + '.tsv')).open() as f:
                rows = list(csv.DictReader(f, delimiter='\t'))
            self.assertEqual(len(rows), total)
            keys = ('graph', 'seed', 'null', 'draw') if file == 'graphs' else ('case', 'seed', 'method')
            self.assertEqual(len({tuple(x[k] for k in keys) for x in rows}), total)


if __name__ == '__main__':
    unittest.main()
