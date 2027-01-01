"""Regression and post-fit integrity tests. Run inside this directory."""
import json
import unittest
from itertools import product

import numpy as np

from terrain import (SEEDS,SEEN,ASK,PANELS,rows,grammar,direction,audit,
                     digest)
from evaluate import DEST, metrics, oracle, aggregate, paired
from followup import enriched
from san.hasa.urhasa.quantity import learn


def get(name):
    return json.loads((DEST/name).read_text())


class Program(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = SEEDS[0]
        cls.x,cls.y,_ = rows(cls.seed,'train')
        cls.tok,cls.labels = grammar(cls.seed)
        cls.f,cls.stats = learn(cls.x,cls.y)

    def test_order_does_not_encode_roles(self):
        alt,stats = learn(self.x[::-1],self.y[::-1])
        self.assertEqual(stats,self.stats)
        self.assertEqual(alt.describe(),self.f.describe())
        self.assertEqual(self.stats['oriented_splits'],510)
        self.assertEqual(self.stats['rectangles'],2)
        self.assertEqual(self.stats['solutions'],1)

    def test_unseen_compositions(self):
        # Exhaustive small independent evaluator, including absent symbols,
        # chains unseen in the generator and alternating reversal tokens.
        t = self.tok
        self.assertEqual(len(self.f.writer.correspondences),2)
        for n in range(1,5):
            for a in product('XYZ',repeat=n):
                gap = a.count('X')-a.count('Y')
                for q in (*ASK,'FEFEC','EFB','FEFEFA'):
                    z = gap*direction(q)
                    expected = self.labels[0 if z>0 else 1 if z<0 else 2]
                    x = tuple(t[k] for k in tuple(q)+a)
                    self.assertEqual(self.f.predict(x),expected)
                    self.assertEqual(self.f.predict(x,'direct'),expected)
                    if q not in SEEN:
                        self.assertIsNone(self.f.predict(x,'lookup'))
        self.assertIsNone(self.f.predict((100,self.tok['X'])))
        self.assertIsNone(self.f.predict((self.tok['A'],)))

    def test_withheld_grounding(self):
        ix = np.arange(len(self.y)).reshape(-1,len(SEEN))[:,:4].ravel()
        f,_ = learn([self.x[i] for i in ix],self.y[ix])
        self.assertIsNotNone(f)
        self.assertIsNone(f.predict(tuple(self.tok[k] for k in 'EBXYY')))

    def test_ambiguity_and_shuffle(self):
        for world,n in [('first',3),('null',0)]:
            f,s = learn(*rows(self.seed,'train',world)[:2])
            self.assertIsNone(f)
            self.assertEqual(s['solutions'],n)
            for c in s['alternatives']:
                self.assertEqual(c['reducer'],'first')
        _,shuffled,_ = rows(self.seed,'train','null')
        def bundles(y):
            return sorted(map(tuple,y.reshape(-1,2*len(SEEN))))
        self.assertEqual(bundles(shuffled),bundles(self.y))

    def test_merely_relabelling_alphabet(self):
        r = {i:i+39 for i in range(9)}
        f,_ = learn([tuple(r[t] for t in a) for a in self.x],(self.y+1)%3)
        self.assertEqual(f.weights,{r[k]:v for k,v in self.f.weights.items()})
        self.assertTrue(all(f.predict(tuple(r[t] for t in x))==(y+1)%3
                            for x,y in zip(self.x,self.y)))


class Archive(unittest.TestCase):
    def test_ground_truth(self):
        for seed in SEEDS:
            tr = rows(seed,'train')
            x,y,g = enriched(seed)
            self.assertEqual(len(x),len(tr[0]))
            self.assertEqual((np.array(tr[1])!=y).sum(),132)
            self.assertTrue(np.array_equal(oracle(seed,x).argmax(1),y))
            self.assertFalse(set(x)&set(rows(seed,'new20')[0]))
            a = audit(seed)
            self.assertEqual(a['train'],[90,45,1080])
            self.assertEqual(a['new20'],[40,10,800])
            self.assertTrue(np.array_equal(tr[1],rows(seed,'train','counter')[1]))
            self.assertEqual(digest(*tr[:2]),get(f'{seed}_program.json')['hash'])

    def test_raw_predictions(self):
        reports = {}
        for seed in SEEDS:
            reports[seed] = report = get(f'{seed}_metrics.json')
            tok,labels = grammar(seed)
            disc = get(f'{seed}_program.json')
            self.assertTrue(all(disc[k]['stats']['solutions']==0
                                for k in ('one','null','random_orientation')))
            self.assertTrue(all(disc[k]['stats']['solutions']==1
                                for k in ('one_direct','both','direct','writer')))
            self.assertEqual(report['counter_novel_joint'],0)
            with np.load(DEST/f'{seed}_raw.npz') as z:
                for panel in PANELS:
                    x,y,g = rows(seed,panel)
                    self.assertTrue(np.array_equal(z[panel+'_y'],y))
                    self.assertTrue(np.array_equal(z[panel+'_gap'],g))
                    self.assertTrue(np.array_equal(z[panel+'_writer'],oracle(seed,x)))
                    for k,row in report['panels'][panel].items():
                        u = z[panel+'_'+k]
                        v = z[panel+'_'+k+'_reversed']
                        self.assertEqual(metrics(u,v,y,g,labels),row)
                    # Independent, direct integer calculation of the primary endpoint.
                    a = z[panel+'_standard'].argmax(1).reshape(-1,10)
                    ok = (a==y.reshape(a.shape))[g!=0]
                    num = sum(int(b[1] and b[6])+int(b[2] and b[7]) for b in ok)
                    self.assertEqual(num/(2*len(ok)),report['panels'][panel]['standard']['novel_joint'])
        self.assertEqual(aggregate(reports)['mean'],get('summary.json')['mean'])
        self.assertEqual(paired([1]*6),2/64)
        self.assertEqual(paired([0]*6),1)


if __name__=='__main__':
    unittest.main()
