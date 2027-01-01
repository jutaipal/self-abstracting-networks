"""Independent checks on the search language and numerical claims."""
import gzip
import json
import unittest
import numpy as np
from san.hasa.urhasa.empirical import pair_features,lengths,vector_terms
from data import read,SEEDS,STEP,ROOT
from relations import fields,roots,inverse
from forward import decode
from simulate import mass
from wire import emit,Reader


class Checks(unittest.TestCase):
    def test_lengths(self):
        rng = np.random.default_rng(76500)
        y = rng.normal(size=(12,3))
        pred = y+10.**np.linspace(-6,0,18)[:,None,None]*rng.normal(size=(18,12,3))
        price,k = lengths(pred,y,STEP)
        for x,n,p in zip(pred,price,k):
            diff = (np.rint(y/STEP)-np.rint(x/STEP)).astype(np.int64)
            z = (diff<<1)^(diff>>63)
            self.assertEqual(n,min(5+z.size*(1+b)+np.sum(z>>b) for b in range(32)))
            s = emit(p,x,y)
            self.assertEqual(len(s),n)
            np.testing.assert_array_equal(Reader(s).reconstruct(x),np.rint(y/STEP)*STEP)

    def test_mixed_terms(self):
        d = read(76301,"fit","coupled",0)
        x = d[0]
        i,j,rows,a,b,u,v = fields(d)
        w = np.random.default_rng(76501).uniform(.2,2,(12,10))
        out = inverse(w,x,i,j,u-a)
        prev = pair_features(x,"vector")
        for weights,answer in zip(w,out):
            y = x.copy()
            y[rows,i],y[rows,j] = u,answer
            np.testing.assert_allclose(pair_features(y,"vector")@weights,prev@weights,rtol=1e-10,atol=1e-10)

    def test_root_solver(self):
        # Validate a non-diagonal Gram form using a perturbation that
        # preserves the linear relation. Only two coordinates enter roots.
        rng = np.random.default_rng(76502)
        x = rng.normal(size=(70,4,3))
        i,j = np.zeros(len(x),int),np.ones(len(x),int)
        w = np.array([1.,2.,4.,3.])
        gram = np.array([[2.,.4,-.5,.8,2.,.3,.4,1.,.5,3.]])
        d = rng.normal(size=(len(x),2))*.01
        a,b = roots(gram,x,i,j,d,w)
        ok = a[0]!=b[0]
        self.assertGreater(sum(ok),35)
        for z in (a,b):
            y = x.copy()
            y[:,0,:2] += d
            y[:,0,2] = z
            y[:,1] -= (y[:,0]-x[:,0])/2
            err = (pair_features(y,"scalar")-pair_features(x,"scalar"))@gram.T
            self.assertLess(abs(err[ok]).max(),1e-10)

    def test_active_pairs(self):
        self.assertEqual(len(vector_terms(4)),530)
        for seed in SEEDS:
            x,y,p,g = read(seed,"test","elastic",0)
            _,_,s,_ = read(seed,"select","elastic",0)
            self.assertFalse(set(map(tuple,p)) & set(map(tuple,s)))
            m = mass(seed)
            self.assertLess(abs(np.einsum("bij,i->bj",x-y,m)).max(),1e-4)
            self.assertLess(abs(np.einsum("bij,i->b",x*x-y*y,m)).max(),1e-3)

    def test_geometry_is_necessary(self):
        # Two possible geometries at the same input have different exits.
        a,b = np.array([1.,0.,0.]),np.zeros(3)
        n = np.eye(3)[:2]
        u = a-2.*5./6.*(n@(a-b))[:,None]*n
        self.assertGreater(abs(u[0]-u[1]).max(),1.6)

    def test_frozen(self):
        ms = json.loads(gzip.decompress((ROOT/"models.json.gz").read_bytes()))
        self.assertEqual(len(ms),64)
        for m in ms:
            x,_,ij,g = read(m["seed"],"test",m["mode"],m["sigma"])
            # Reversing each axis as an unoriented line should not change
            # the retained elastic program's prediction.
            if m["mode"]=="elastic":
                f = m["forward"]["best"]
                np.testing.assert_allclose(decode(f,x,ij,g),decode(f,x,ij,-g),atol=1e-12)
            if m["mode"]=="shuffle":
                self.assertNotEqual(m["vector"]["family"],"rule")
            if m["mode"]=="coupled":
                self.assertEqual(m["vector"]["packet"][:10],"1111010000")


if __name__=="__main__":
    unittest.main()
