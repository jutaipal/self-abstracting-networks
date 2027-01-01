import unittest
import numpy as np
from benchmarks.urhasa.voice.multisinger.identity.whole import complete
from benchmarks.urhasa.voice.multisinger.identity.sequence import gram
from benchmarks.urhasa.voice.multisinger.identity.continuous import basis,make,restore,decode,RANKS


class TestIntact(unittest.TestCase):
    def test_incomplete_never_indexed(self):
        p = np.array([0,17,18,662,663,674,677])
        np.testing.assert_array_equal(complete(p,np.full(678,3.),np.zeros(678)),[18,662])

    def test_whole_trajectory(self):
        x = np.random.default_rng(290451).integers(-30000,30000,16077,dtype='<i2')
        b = basis([np.roll(x,7)])
        prev=x.nbytes
        for k in RANKS:
            q=make(x,b,k)
            self.assertLess(len(q.payload),prev)
            prev=len(q.payload)
            self.assertEqual(len(x),len(decode(q.payload,b)))
            self.assertEqual(x.tobytes(),restore(q.payload,q.detail,b))
            with self.assertRaises(ValueError):
                restore(q.payload+b'x',q.detail,b)

    def test_composition(self):
        x,y=np.array([0,0,1,0]),np.array([0,1,0,0])
        for k in (1,2):
            np.testing.assert_array_equal(gram(x,k,1),gram(y,k,1))
        self.assertFalse(np.array_equal(gram(x,3,1),gram(y,3,1)))
