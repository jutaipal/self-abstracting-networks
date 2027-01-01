import json
import unittest
from pathlib import Path

import numpy as np
from san.hasa.red_plenty import ContinuousKantorovichMixResult
from one import one
from sources import TEST
from tables import compose,Partition
from terrain import trials,oracle
from run import stats,MODES


class Audit(unittest.TestCase):
    def test_one(self):
        db = json.loads(Path('results/strict_frozen.json').read_text())
        bank = {'learned':db['banks']['84405']['learned']}
        for mx in (None,ContinuousKantorovichMixResult(**db['mixers']['random'])):
            out,run = one(bank,[0,-16,16],-2432,np.ones(6)/6,mx)
            self.assertEqual(out['term'],('u0',('u1',2,0),1))
            def h(x,y,z):
                u = -9*z+7*x+z*x
                return 2*u-10*y-u*y
            pts = np.array([[11,8,-4,3,1],[19,-22,1,33,4],[0,-16,16,31,17]])
            x,y,z,u,v = pts.T
            f,outer,nested = run(pts)
            self.assertTrue(np.array_equal(f,h(x,y,z)))
            self.assertTrue(np.array_equal(nested,h(f,u,v)))
            self.assertTrue(np.array_equal(outer,2*f-10*u-f*u))
        for label,status in [(0,'ambiguous'),(1,'unsupported')]:
            out,fn = one(bank,[0,0,0],label,np.ones(6)/6)
            self.assertIsNone(fn)
            self.assertEqual(out['status'],status)

    def test_permutation(self):
        bank = json.loads(Path('results/strict_frozen.json').read_text())['banks']['84406']
        space = compose(bank,np.ones(6)/6)
        rev = compose({'learned':bank['learned'][::-1]},np.ones(6)/6)
        self.assertTrue(np.array_equal(space.coeff,rev.coeff))
        self.assertTrue(np.allclose(space.mass,rev.mass))

    def test_independent_probabilities(self):
        rng = np.random.default_rng(300)
        mx = ContinuousKantorovichMixResult(**json.loads(Path('results/red.json').read_text())['mixers']['random'])
        for _ in range(18):
            z = rng.integers(-5,6,120)
            w = rng.random(len(z))
            part = Partition(z,w,mx)
            ids = rng.integers(0,len(z),60)
            y = z[ids]
            rec = stats(part,y,ids,'on')
            for j,i in enumerate(ids):
                ix = np.flatnonzero(z==y[j])
                prob = (1-mx.alpha_star)/len(ix)+mx.alpha_star*w[ix]/sum(w[ix])
                actual = prob[ix==i][0]
                self.assertAlmostEqual(rec['truth_mass'][j],actual)
                self.assertAlmostEqual(rec['brier'][j],sum((prob-(ix==i))**2))
                self.assertEqual(rec['unique'][j],len(ix)==1)

    def test_exclusion_and_assignment_counts(self):
        all_keys = set()
        for prefix,banks in [('bank',TEST),('strict',range(84405,84413))]:
            for s in banks:
                with np.load(f'results/{prefix}_{s}.npz',allow_pickle=False) as rows:
                    targets = rows['targets']
                    keys = set(map(tuple,targets*targets[:,13:14]))
                    self.assertTrue((abs(targets[:,13])==1).all())
                    self.assertFalse(keys & all_keys)
                    all_keys |= keys
                    pool = rows['pools' if prefix=='strict' else 'pool']
                    self.assertEqual(len(np.unique(pool.reshape(-1,3),axis=0)),512)
                    abc = rows['source' if prefix=='strict' else 'coeff_source']
                    active = rows['choices'][MODES.index('active')]
                    oracle_y = oracle(abc,trials(),pool[np.arange(8),active])
                    self.assertTrue(np.array_equal(oracle_y,rows['answers'][MODES.index('active')]))
