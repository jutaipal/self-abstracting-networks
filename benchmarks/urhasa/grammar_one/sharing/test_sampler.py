"""UR-SH-01 regression. No fourth operation may be evaluated for a triple."""
import json
from itertools import product
import unittest
import numpy as np
import data
from induce import powers
from search import design
from .learn import OUT
from .panels import example


class Sampling(unittest.TestCase):
    def test_three_and_four(self):
        for n in (3,4):
            (samples,x,y,pool,seed),abc,rules=example(n)
            self.assertEqual(len(samples),n)
            self.assertEqual(y.shape,(20*n,64))
            self.assertEqual(np.linalg.matrix_rank(design(x[:48],powers(3))),35)
            self.assertTrue(np.all(abs(x).max(axis=1)>5))
            self.assertEqual(len(np.unique(x,axis=0)),64)
            np.testing.assert_array_equal(x,example(n)[0][1])
            self.assertFalse(set(map(tuple,x)) & set(map(tuple,pool)))
            if n==4:
                np.testing.assert_array_equal(x,data.past(seed,0,abc)[0])

    def test_original_draw(self):
        with np.load(OUT/'inputs.npz') as r:
            for k in r.files:
                if k.endswith('_x'):
                    x,_,_=data.history_design(int(k[:-2]),0,16,80)
                    np.testing.assert_array_equal(x,r[k])

    def test_transfer(self):
        archive=json.loads((OUT/'archive.json').read_text())
        new=json.loads((OUT/'blind.json').read_text())
        self.assertEqual(archive['panels'],new['panels'])
        self.assertEqual(len(new['observations']),22)
        carried=json.loads((OUT/'blind_check.json').read_text())
        self.assertEqual(carried['summary']['trials'],1598)
        self.assertEqual(carried['summary']['correct'],1598)
