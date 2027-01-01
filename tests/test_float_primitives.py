"""Independent checks of the float32 writer, coding and boundary behaviour."""
import functools
import unittest

import numpy as np

from san.hasa import (DenseReLU,literal_pairs,read_pairs,pair_sweep,
                      relative_error,select_pairs)
from san.hasa.float_primitives import CYCLE
from san.hasa import make_class_guard, guarded_classes


def model(w,b=None):
    w = np.asarray(w,np.float32)
    return DenseReLU((w,),(np.zeros(w.shape[1],np.float32) if b is None else b,))


class FloatPrimitives(unittest.TestCase):
    def test_planted_shared_direction(self):
        a = np.arange(1,9,dtype=np.float32)
        net = model([a,a/2,a,-a])
        g, = pair_sweep(net,penalties=[1000])
        self.assertEqual(g.bill()["definitions"],2)
        self.assertEqual(g.bill()["learned"],1)
        self.assertEqual(g.bill()["calls"],16)
        self.assertEqual(relative_error(net,g),0)
        x = np.arange(40,dtype=np.float32).reshape(10,4)
        expected = (x[:,0]+x[:,1]/2+x[:,2]-x[:,3])[:,None]*a
        np.testing.assert_array_equal(g.logits(x),expected)
        for packed in (False,True):
            b = g.code(packed)
            got = read_pairs(b)
            self.assertEqual(got.code(packed),b)
            np.testing.assert_array_equal(got.logits(x),expected)
            for bad in (b[:-1],b+b"x"):
                with self.assertRaises(ValueError):
                    read_pairs(bad)

    def test_error_is_not_prediction_guarantee(self):
        # First two outputs exchange their order near a decision boundary.
        m = model([[1,1,1,1],[1,1.0001,1,1]],np.array([0,0,-1,-1],np.float32))
        x = np.array([[-2.,1.]],np.float32)
        g, = pair_sweep(m,penalties=[1000])
        self.assertLess(relative_error(m,g),.0001)
        self.assertEqual(m.logits(x).argmax(),1)
        self.assertEqual(g.logits(x).argmax(),0)
        ids,_,_ = guarded_classes(g,make_class_guard(m,g),x)
        self.assertEqual(ids[0],-1)
        chosen,t = select_pairs(m,[g],x,[1])
        self.assertFalse(t[0]["accepted"])
        self.assertEqual(chosen.bill()["calls"],0)

    def test_compare_svd_enumeration(self):
        # Enumerate every allowed next segment. SVD is independent of the
        # analytic eigenvalue used by the writer.
        rng = np.random.default_rng(22)
        for _ in range(12):
            w = rng.normal(size=(2,9)).astype(np.float32)
            m = model(w)
            w = w.astype(float)
            order = np.argsort(np.arctan2(w[1],w[0])%np.pi)
            for r in (.5,1.,2.):
                lam = 3./np.mean(w*w)

                @functools.lru_cache(None)
                def best(i):
                    if i==w.shape[1]:
                        return 0.
                    value = best(i+1)
                    for j in range(i+2,w.shape[1]+1):
                        b = w[:,order[i:j]]
                        err = np.linalg.svd(b,compute_uv=False)[1]**2
                        hand = min(np.sum((b[0]+s*b[1])**2)/2 for s in (1,-1))
                        value = max(value,best(j)+4*r*(j-i)-2-(j-i)
                                    -min(lam*err+4*r,lam*hand))
                    return value

                g, = pair_sweep(m,prices=[r],penalties=[3])
                raw = literal_pairs(m).bill()
                bill = g.bill()
                score = (r*(raw["math_bytes"]-bill["math_bytes"])
                         +raw["graph_bytes"]-bill["graph_bytes"]
                         -lam*np.sum((w-g.expand().weights[0])**2))
                self.assertAlmostEqual(score,max(best(0)-1,0),places=4)

    def test_repricing_and_roundtrip(self):
        rng = np.random.default_rng(626)
        w = (rng.normal(size=(8,24)).astype(np.float32),
             rng.normal(size=(24,3)).astype(np.float32))
        net = DenseReLU(w,tuple(rng.normal(size=l.shape[1]).astype(np.float32) for l in w))
        x = rng.normal(size=(65,8)).astype(np.float32)
        gs = pair_sweep(net,prices=CYCLE,penalties=(80.,)*5)
        self.assertEqual(gs[0].code(),gs[-1].code())
        self.assertGreater(len({g.code() for g in gs}),1)
        for g in gs:
            self.assertEqual(len(g.code()),g.bill()["bytes"])
            pred = read_pairs(g.code(True)).logits(x)
            np.testing.assert_array_equal(g.logits(x),pred)
            np.testing.assert_allclose(pred,g.expand().logits(x),atol=2e-5,rtol=2e-5)
        chosen,_ = select_pairs(net,gs,x,np.zeros(len(x),int),e=0)
        self.assertEqual(chosen.code(),literal_pairs(net).code())

    def test_guard_checks_scores(self):
        rng = np.random.default_rng(4851)
        net = model(rng.normal(size=(12,17)))
        g, = pair_sweep(net,penalties=[85])
        x = rng.normal(size=(512,12))
        guard = make_class_guard(net,g)
        self.assertEqual(len(guard),60)
        ids,got,r = guarded_classes(read_pairs(g.code(True)),guard,x)
        z = net.logits(x)
        np.testing.assert_array_equal(got,g.logits(x))
        self.assertTrue(np.all(np.linalg.norm(z.astype(float)-got,axis=1)<=r))
        ok = ids>=0
        self.assertTrue(ok.any())
        np.testing.assert_array_equal(ids[ok],z.argmax(1)[ok])
        with self.assertRaises(ValueError):
            guarded_classes(literal_pairs(net),guard,x)
        with self.assertRaises(ValueError):
            guarded_classes(g,guard[:-1],x)

    def test_domains(self):
        z = model(np.zeros((2,1)))
        g, = pair_sweep(z,penalties=[1])
        self.assertEqual(relative_error(z,g),0)
        self.assertEqual(g.code(),read_pairs(g.code()).code())
        for price in ([],[0],[np.nan]):
            with self.assertRaises(ValueError):
                pair_sweep(z,prices=price)
        with self.assertRaises(ValueError):
            pair_sweep(model([[1,1]]))
        with self.assertRaises(ValueError):
            select_pairs(z,[],np.ones((2,2)),[0,0],e=-1)


if __name__=="__main__":
    unittest.main()
