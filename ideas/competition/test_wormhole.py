"""Tests for the stand-alone GPU experiment. Run on CPU from this directory."""
import copy
import csv
import io
import itertools
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import wormhole as w
import numpy as np
import torch


class Trial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = w.design(0, 99001, True)
        cls.x, cls.y, cls.vx, cls.tx, cls.te = w.dataset(cls.cfg, "cpu")

    def test_balanced(self):
        for run in (0, 1, 2):
            jobs = [w.design(run*12+i, 11, False) for i in range(12)]
            self.assertEqual({row['seed'] for row in jobs}, {11+run})
            self.assertCountEqual([(r['n'], r['depth'], r['scale']) for r in jobs],
                                  itertools.product((1024, 4096), (2, 4, 8), (3, 10)))

    def test_views(self):
        n = self.cfg['n']
        views = [*self.x.split(n), self.vx]
        for a, b in itertools.combinations(views, 2):
            self.assertTrue(((a-b).norm(dim=1) > 0).all())
        self.assertEqual(len(torch.unique(torch.cat([*views, self.tx[:n]]), dim=0)), 5*n)
        self.assertTrue(torch.equal(self.y[:n].repeat(3), self.y))
        self.assertEqual((self.te[:, 1] > 0).sum(), len(self.te)//16)
        np.testing.assert_allclose(self.te.mean(0), [0., 0.])

    def test_route_matches_analytic_correction(self):
        base = w.init(self.cfg, 'cpu')
        state = copy_state(base)
        for src in range(len(base)-2):
            donors = {j: [j, j+1] for j in range(src+1, len(base)-1)}
            with torch.no_grad():
                model = w.edit(base, "route", src, donors, None, self.x, self.y, 100)
                self.assertEqual([p.shape for p in model.parameters()], [p.shape for p in base.parameters()])
                # Measure the isolated background by disconnecting the last two output weights.
                isolated = copy.deepcopy(model)
                isolated[-1].weight[0, donors[len(model)-2]] = 0.
                h, background = w.forward(isolated, self.x)
                v, b = w.ridge(w.array(h[src]), w.array(self.y)-w.array(background))
                for u in (self.x, self.tx):
                    h, background = w.forward(isolated, u)
                    target = w.array(background) + w.array(h[src]) @ v + b
                    actual = w.array(w.forward(model, u)[1])
                    np.testing.assert_allclose(actual, target, rtol=1e-5, atol=2e-6)
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(state, base.parameters())))

    def test_last_and_tangent(self):
        base = w.init(self.cfg, 'cpu')
        src, donors, last, stats, probes, pairs = w.inspect(base, self.x, self.y, self.vx)
        last_net = w.edit(base, 'last', src, donors, last, self.x, self.y, 100)
        valid = w.mse(w.array(w.forward(last_net, self.vx)[1])-w.array(self.y[:len(self.vx)]))
        self.assertAlmostEqual(valid, stats['last_valid'], places=6)
        self.assertEqual(stats['early_valid'], min(p['valid'] for p in probes[:-1]))
        self.assertEqual(len(pairs), 6)
        self.assertGreater(stats['tangent_total'], 0.)
        h, out = w.forward(base, self.x)
        q = np.linspace(-1., 1., len(out))
        energy = w.tangent(base, out, q)
        expected = np.linalg.norm(w.array(h[-1]).T @ q / np.linalg.norm(q))**2
        self.assertAlmostEqual(energy[-1], expected, places=4)

    def test_cofiring(self):
        h = np.eye(6)
        pairs, chains = w.cofire([h, h, h, h])
        self.assertEqual(chains, [1., 1., 1.])
        self.assertAlmostEqual(pairs[0]['cka'], 1.)
        _, chains = w.cofire([h, h, h*0, h])
        self.assertEqual(chains, [1., 0., 0.])

    def test_archive_and_paired_metrics(self):
        result = w.run_one(self.cfg, 'cpu')
        json.dumps(result, allow_nan=False)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/'manifest.json').write_text('{}')
            w.report(out, [result])
            with zipfile.ZipFile(out/'morning.zip') as z:
                self.assertIsNone(z.testzip())
                rows = list(csv.DictReader(io.StringIO(z.read('results.tsv').decode()), delimiter='\t'))
                self.assertCountEqual([(r['arm'], int(r['step'])) for r in rows],
                                      itertools.product(w.ARMS, self.cfg['steps']))
                self.assertEqual((out/'summary.tsv').read_bytes(), z.read('summary.tsv'))
        for row in result['results']:
            self.assertAlmostEqual(row['test'], (row['rare']+15*row['common'])/16)
        for row in w.summary([result]):
            self.assertAlmostEqual(row['adam_minus_route'], row['adam_mse']-row['route_mse'])


def copy_state(base):
    return [p.detach().clone() for p in base.parameters()]


if __name__ == '__main__':
    unittest.main()
