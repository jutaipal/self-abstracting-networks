import itertools
import unittest
import numpy as np

import incidence
import joint
import recover as rec
import recording
import settle
import sleep as sl


class Algebra(unittest.TestCase):
    def test_pairwise_ambiguity(self):
        all_bits = np.array(list(itertools.product((0,1),repeat=3)))
        a,b = (all_bits[all_bits.sum(1)%2==k] for k in (0,1))
        np.testing.assert_array_equal(a.T@a,b.T@b)
        self.assertEqual(a.prod(1).sum(),0)
        self.assertEqual(b.prod(1).sum(),1)

    def test_kernel(self):
        bits = np.array(list(itertools.product((0,1),repeat=4)))
        nodes,arity = rec.dictionary(4)
        for d,k in incidence.kernels(bits[:8],bits):
            grams = []
            for order in range(1,d+1):
                f = rec.fire(bits,nodes[arity==order])
                grams.append((f@f[:8].T)/f[0].sum())
            np.testing.assert_allclose(k,np.mean(grams,axis=0))

    def test_zeta_and_relu(self):
        rng = np.random.default_rng(88)
        bits = rng.integers(0,2,(70,5))
        y = rng.normal(size=len(bits))
        nodes,_ = rec.dictionary(5)
        np.testing.assert_allclose(rec.zeta(bits,y),rec.fire(bits,nodes).T@y,atol=1e-12)
        beta = rng.normal(size=len(nodes)+1)
        np.testing.assert_allclose(rec.predict(bits,nodes,beta),rec.compiled(bits,nodes,beta))

    def test_nested_pairs(self):
        for d in range(1,5):
            table = rec.dictionary(d)[0]
            i,j = joint.pairs(d)
            exact = [(a,b) for a,x in enumerate(table) for b,y in enumerate(table)
                     if np.any(x!=2) and rec.implies(y,x)]
            self.assertCountEqual(list(zip(i,j)),exact)

    def test_distribution_and_rules(self):
        x,y,paired,xt,eff = rec.make(20011,10,'dense')
        w = np.random.default_rng(55).normal(size=(x.shape[1],32))
        m,b,defect = rec.factors(x,w,'paired',7,paired[:2])
        self.assertLess(defect,1e-15)
        for fn in (joint.fit,rec.fit):
            rules,beta = fn((x-b)@m>0,y)
            self.assertEqual(len(rules),2)
            self.assertTrue(rec.implies(rules[1],rules[0]))
            test = (xt-b)@m>0
            out = rec.compiled(test,rules,beta)
            np.testing.assert_allclose(out,eff@[2.,-3.],atol=1e-10)

    def test_strong_simplex_alias(self):
        x,y,_,xt,eff = rec.make(20012,15,'simplex')
        w = np.random.default_rng(123).normal(size=(x.shape[1],32))
        m,b,_ = rec.factors(x,w,'one',7)
        rules,beta=rec.fit((x-b)@m>0,y)
        t = (xt-b)@m
        self.assertGreater(np.mean((rec.predict(t>0,rules,beta)-eff@[2.,-3.])**2),.5)
        decoded = rec.decode(t,rec.threshold(x,m.shape[1]))
        np.testing.assert_allclose(rec.predict(decoded,rules,beta),eff@[2.,-3.],atol=1e-9)

    def test_compiled_example(self):
        from compile_rules import example,Circuit
        circuit,x,eff,p = example()
        self.assertEqual(circuit.directions.shape,(136,4))
        self.assertEqual(circuit.clauses.shape,(2,4))
        self.assertTrue(rec.implies(circuit.clauses[1],circuit.clauses[0]))
        self.assertAlmostEqual(np.mean((circuit(x)-eff@[2.,-3.])**2),.004832691127,places=6)
        empty = Circuit(np.empty((3,0)),np.zeros(0),np.empty((0,0)),np.array([1.5]))
        np.testing.assert_allclose(empty(np.ones((7,3))),1.5)

    def test_adaptive_independent(self):
        bits = np.array(list(itertools.product((0,1),repeat=8)))
        bits = bits[bits.sum(1)%2==0]
        y = 2.*bits[:,:2].prod(1)-3.*bits[:,2:6].prod(1)
        rules,beta = joint.adaptive(bits,y)
        self.assertEqual(len(rules),2)
        self.assertFalse(rec.implies(rules[1],rules[0]))
        np.testing.assert_allclose(rec.predict(bits,rules,beta),y,atol=1e-9)

    def test_graph(self):
        self.assertIsNone(recording.design(np.array([[0,1,2],[0,1,2]])))
        p = np.array([[0,1,2],[1,2,0]])
        state = np.array([[1.,0.],[-1.,0.],[0.,0.]])
        tag = np.array([[1.,.3],[-1.,.2],[0.,-.5]])
        obs = (3+state[None]+tag[p]).reshape(-1,2)
        s,t,m = recording.components(recording.design(p),obs)
        np.testing.assert_allclose(s,state,atol=1e-12)
        np.testing.assert_allclose(t,tag,atol=1e-12)
        np.testing.assert_allclose(recording.retrieve(obs,s,t,m,1)[0],np.tile(state,(2,1)),atol=1e-12)

    def test_both_stable_endpoints(self):
        # s -> clip(2*ReLU(s)-.5) has endpoints -.5 and 1 with separator .5.
        z = np.zeros((4,1))
        pars = (np.ones(1),.25,1.)
        s = settle.settle(settle.prefixes(z,pars),2.,np.array([-.9,.4,.5,.7]))
        np.testing.assert_allclose(s,[-.5,-.5,.5,1.])
        np.testing.assert_allclose(settle.settle(settle.prefixes(z,(pars[0],0.,1.)),1.,
                                                np.array([-.5,.2,.3,.6])),[0.,.2,.3,.6])

    def test_fixed_points(self):
        rng = np.random.default_rng(819)
        u = rng.uniform(0,1,7)
        u[0] = 0.
        pars = u/np.linalg.norm(u),1.,4.
        z = rng.normal(size=(64,7))
        table = settle.prefixes(z,pars)
        initial = rng.uniform(-4,4,len(z))
        for gain in (0.,.5,.9,1.1,1.5):
            direct = settle.settle(table,gain,initial)
            ref,_ = sl.run_mode(z,pars,gain,3000,True,initial)
            np.testing.assert_allclose(direct,ref,atol=1e-9)


if __name__=='__main__':
    unittest.main()
