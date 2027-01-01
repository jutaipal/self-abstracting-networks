"""No GPU or downloaded data needed. Run with python -m unittest."""
import unittest
import numpy as np
from gate import admit, spend
from graph_writer import (Edit, candidates, packed, ir, BASE, GRAMMAR, NAMES,
                          SITES, MAGNITUDES, fields, writer)
from graph_trial import generate, trial


class Admission(unittest.TestCase):
    def test_empty_and_malformed(self):
        a=np.arange(10,dtype=np.float32)
        self.assertFalse(admit(a,a,np.empty((10,0))).weights)
        for g in [np.zeros((10,2)), np.zeros((10,0))]:
            d=admit(a,a,g)
            self.assertEqual(d.apply(a,g).tobytes(),a.tobytes())
        for g in [np.full((10,1),np.nan), np.ones((9,2)), np.ones((10,10))]:
            with self.assertRaises(ValueError):
                admit(a,a,g)
        with self.assertRaises(ValueError):
            admit(a,a,np.ones((10,1)),priorities=[-1])
        with self.assertRaises(ValueError):
            admit(a,a,np.ones((10,1)),permutations=99)
        with self.assertRaises(ValueError):
            admit(a,a,np.ones((10,1)),reserve=0.)

    def test_signed_control(self):
        x=np.arange(-5,5,dtype=float)
        d=admit(-x,np.zeros_like(x),x[:,None])
        self.assertEqual(d.weights,(0.,))
        both=admit(-x,np.zeros_like(x),np.column_stack([x,-x]))
        self.assertAlmostEqual(both.weights[0],0.)
        self.assertAlmostEqual(both.weights[1],1.)

    def test_overlap(self):
        b=np.zeros(48)
        y=np.full(48,3.)
        g=np.full((48,2),4.)
        self.assertLess(np.mean((y-g[:,0])**2),np.mean(y**2))
        self.assertGreater(np.mean((y-g.sum(1))**2),np.mean(y**2))
        d=admit(y,b,g)
        self.assertAlmostEqual(sum(d.weights),.75,places=7)
        np.testing.assert_allclose(d.apply(b,g),y,atol=1.e-7)
        self.assertEqual(d.apply(b,g,rollback=True).tobytes(),b.tobytes())
        self.assertAlmostEqual(d.lower,432.)

    def test_reserve_and_batched_loss(self):
        g=np.random.default_rng(3)
        for k in (1,3,9):
            a=g.normal(size=(81,4,k))
            a[:,:,1:]+=.4*a[:,:,:1]
            b=g.normal(size=a.shape[:-1])
            y=b+a@np.linspace(.3,.8,k)+1.8*g.normal(size=b.shape)
            strict=admit(y,b,a)
            loose=admit(y,b,a,reserve=.1)
            self.assertGreaterEqual(loose.lower+1.e-8,.1*strict.lower)
            self.assertGreaterEqual(loose.observed+1.e-8,strict.observed)
            self.assertTrue(set(np.flatnonzero(loose.weights))<=set(np.flatnonzero(strict.weights)))
            for d in (strict,loose):
                self.assertGreater(d.lower,0.)
                self.assertAlmostEqual(d.observed,np.sum((y-b)**2-(y-d.apply(b,a))**2))

    def test_spending(self):
        self.assertAlmostEqual(sum(spend(i) for i in range(1,1000)),.05*(1-.001))
        with self.assertRaises(ValueError):
            spend(0)

    def test_cluster_permutation(self):
        v=np.arange(20,dtype=float)
        y=np.repeat(v[:,None],8,axis=1)
        a=admit(y,np.zeros_like(y),y[:,:,None],permutations=99,seed=1)
        self.assertEqual(a.permutation_p,.01)
        # Identical rows cannot establish association, even with big marginal scores.
        x=np.ones_like(y)*100
        c=admit(x,np.zeros_like(y),x[:,:,None],permutations=99,seed=1)
        self.assertEqual(c.permutation_p,1.)
        self.assertEqual(c.weights,(0.,))


class Graph(unittest.TestCase):
    def test_specialisation(self):
        """All 420 shadow programs, both sites around the square plus upstream."""
        a,x=generate(np.random.default_rng(91),2)
        g=packed(a,x)
        m,z=fields(a,x)
        out=candidates(a,x)
        run=lambda p:ir.execute_program(p,g).value
        original=run(BASE)
        np.testing.assert_allclose(original,(m*m).ravel(),atol=1e-14)
        for j,k in enumerate(NAMES):
            np.testing.assert_allclose(z[:,:,j].ravel(),run(GRAMMAR[k]),atol=1.e-14)
            for i,site in enumerate(SITES):
                for h,amp in enumerate(MAGNITUDES):
                    e=Edit(site,k,amp)
                    np.testing.assert_allclose(e.pair(g),out[:,:,i,j,h,:].reshape(-1,2),atol=2.e-14)
                    self.assertEqual(original.tobytes(),run(e.program(1,True)).tobytes())
        self.assertEqual(original.tobytes(),run(BASE).tobytes())

    def test_even_term(self):
        a,x=generate(np.random.default_rng(2),6,True)
        g=packed(a,x)
        _,z=fields(a,x)
        name="x?*diff"
        v=z[:,:,NAMES.index(name)].ravel()
        self.assertTrue(np.any(v))
        np.testing.assert_allclose(Edit("mix",name,.7).pair(g).mean(1),.49*v*v,atol=1.e-14)
        np.testing.assert_allclose(Edit("out",name,.7).pair(g).mean(1),0.,atol=1.e-14)

    def test_replay_and_hidden_evaluation(self):
        row,_=trial("interior",32001,1)
        again,_=trial("interior",32001,1)
        self.assertEqual(row,again)
        a,x=generate(np.random.default_rng(51),6)
        r=writer((a,x,x,np.arange(6)),(a,x,x,np.arange(6)),99)
        # Deliberate same-input unit fixture checks deterministic API shapes only.
        g=packed(a,x)
        first=r.edit.pair(g)
        g.y[:]=np.nan
        np.testing.assert_array_equal(r.edit.pair(g),first)


if __name__=="__main__":
    unittest.main()
