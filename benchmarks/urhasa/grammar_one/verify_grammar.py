"""Independent verification of the fit boundary, code, scoring and counterexample."""
from collections import Counter
from pathlib import Path
import json
import unittest
import numpy as np

import data
import induce
from one import load,ROOT
from search import Catalogue,Response,design
from evaluate import tup
from calibrate import digest


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = json.loads((ROOT/'fit.json').read_text())
        cls.cal = json.loads((ROOT/'calibration.json').read_text())
        cls.learner = load(85106,0)

    def test_no_deep_calibration(self):
        self.assertEqual(self.cal['fit_sha256'],digest())
        with np.load(ROOT/'train.npz') as z:
            seen = set()
            for s,a in data.banks():
                for left,right,c in a:
                    h = tuple(sorted((left*c,right*c)))
                    self.assertNotIn(h,seen)
                    seen.add(h)
                for w in range(2):
                    x,y,_,terms = data.past(s,w,a)
                    self.assertEqual(len(terms),80)
                    np.testing.assert_array_equal(z[f'b{s}_{w}_y'],y)
                    self.assertTrue(np.all(abs(x).max(axis=1)>5))
                    code = f'{s}_{w}'
                    self.assertEqual(code in self.cal['trace'],s in data.CAL)
                    if s in data.CAL:
                        d = self.cal['trace'][code]
                        self.assertFalse(set(map(tuple,y[d['held']])) & set(map(tuple,y[d['train']])))
                    mat = design(x[:48],induce.powers(3))
                    self.assertEqual(np.linalg.matrix_rank(mat),mat.shape[1])
                    self.assertFalse(self.fit[str(s)]['worlds'][w]['permuted']['rules'])

    def test_fork_counterexample(self):
        def no_forks(t):
            if type(t) is int:
                return True
            return (type(t[1]) is int or type(t[2]) is int) and all(map(no_forks,t[1:]))
        for s,a in data.banks():
            for rules in data.laws(s):
                for size in (1,2):
                    self.assertTrue(all(no_forks(t) for t in data.legal(rules,size)))
                new = data.legal(rules,3)
                self.assertEqual(sum(not no_forks(t) for t in new),32)
                self.assertEqual(len(new),288)

    def test_actual_call(self):
        l = self.learner
        for red in (True,False):
            info,fn = l.answer([1,-2,5],-6,red=red)
            self.assertEqual(info['count'],1)
            self.assertEqual(info['term'],('u2',('u3',2,1),('u0',1,0)))
            self.assertEqual(fn(1,-2,5),-6)
            self.assertEqual(fn(1,2,3),10)
            self.assertIsNone(l.answer([0,0,0],0,red=red)[1])
            self.assertIsNone(l.answer([0,0,0],1,red=red)[1])

    def test_active_is_label_blind(self):
        l = self.learner
        with np.load(ROOT/'test_85106_0.npz') as raw:
            for pool,idx in zip(raw['pool'],raw['active']):
                self.assertEqual(l.ask(pool),idx)
                y = l.cat.predict(pool)[:,l.prior>0]
                self.assertEqual(idx,int(np.argmax([len(set(v)) for v in y])))

    def test_literal_score(self):
        l = self.learner
        with np.load(ROOT/'test_85106_0.npz') as raw:
            x = raw['pool'][1,0]
            ids = raw['target_ids']
            vals = l.cat.predict(x[None,:])[0]
            mix = l.mixer['random']
            prob = Response(vals,l.prior,mix)
            got = prob.score(ids,'on')
            for j,i in enumerate(ids):
                keep = np.flatnonzero((vals==vals[i])&(l.prior>0))
                p = (1-mix.alpha_star)/len(keep)+mix.alpha_star*l.prior[keep]/l.prior[keep].sum()
                self.assertAlmostEqual(got['brier'][j],np.sum((p-(keep==i))**2))
                best = keep[abs(p-p.max())<1.e-12]
                self.assertAlmostEqual(got['exact'][j],float(i in best)/len(best))

    def test_grammar_order_is_inferred(self):
        # Unit level. Same operator alphabet, all terminal substitutions legal.
        cat = self.learner.cat
        shallow = [t for t,c in zip(cat.trees,cat.sizes) if c==1]
        self.assertEqual(induce.infer(shallow,cat.lang,3)['order'],0)
        self.assertEqual(self.fit['85106']['worlds'][0]['full']['order'],1)

    def test_cross_bank_functions(self):
        used=set()
        for s in data.TEST:
            for w in (0,1):
                with np.load(ROOT/f'test_{s}_{w}.npz') as r:
                    keys = set(map(tuple,r['target_coeff']))
                    self.assertFalse(used&keys)
                    used |= keys
                    self.assertTrue(set(r['target_ids']).isdisjoint(r['old_ids']))
        self.assertEqual(len(used),4516)
