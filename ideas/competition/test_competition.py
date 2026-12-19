"""Algebra, back-transforms and experiment integrity."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from trial import task,grid,hidden,checkpoints,start,behavior,N
from algebra import contrast,corr,rewire
from reverse import gate_corr,energy_gradient,paired_readout
from summary import load


class Tests(unittest.TestCase):
    def test_known_competitors(self):
        # The four-unit example is also an exact check on the intercept.
        from figures import exact
        train,cross,transfer,v = exact()
        c = np.array([[1,1/np.sqrt(5)],[1/np.sqrt(5),1]])
        assert_allclose(train,np.tile(c,(2,2)),atol=1e-12)
        assert_allclose(cross,np.kron(np.eye(2),c),atol=1e-12)
        assert_allclose(v,[2,-3,0,0],atol=1e-12)
        assert_allclose(transfer@transfer,transfer,atol=1e-12)

    def test_held_out_combinations_and_anova(self):
        x,y,p = task(9000,5)
        signal = x-p[1]
        self.assertLessEqual((signal@p[0].T).max(),6.00001)
        self.assertEqual(int((p[2][:,1]>0).sum()),8)
        net = start(123,x.shape[1])
        h = grid(net,p)
        assert_allclose(h[4,5],hidden(p[0][4]+p[1][5],net),atol=1e-12)
        cov = sum(contrast(h))
        assert_allclose(cov,np.cov(h.reshape(-1,len(net[2])).T,bias=True),atol=1e-12)
        assert_allclose(net[2]@cov@net[2],np.var(h@net[2]))

    def test_exact_choices(self):
        x,y,p = task(9001,3)
        g = p[2]@[2.,-3.]
        for mix in (0.,.25,1.):
            f = mix*g[:,None]+(1-mix)*y
            # Feed known outputs to the metric as a single synthetic unit.
            one = np.zeros((x.shape[1],1)),np.zeros(1),np.ones(1),np.zeros(1)
            s = behavior(x,y,p,one,f[:,:,None])
            assert_allclose([s[k] for k in ('rule_gain','id_gain','parent','exception')],
                            [mix,1-mix,mix,mix],atol=1e-12)

    def test_gaussian_gate(self):
        rng = np.random.default_rng(456)
        w = rng.normal(size=(4,6))
        u = w/np.linalg.norm(w,axis=0)
        c = gate_corr(w,np.zeros(6))
        assert_allclose(c,2*np.arcsin(np.clip(u.T@u,-1,1))/np.pi,atol=2e-8)
        b = rng.normal(size=6)*.35
        measured = corr(rng.normal(size=(200000,4))@w+b>0)
        assert_allclose(gate_corr(w,b),measured,atol=.012)

    def test_covariance_gradient(self):
        rng = np.random.default_rng(128)
        x = rng.normal(size=(130,4))
        w,delta = rng.normal(size=(2,4,7))
        b = rng.normal(size=7)

        def energy(a):
            c = np.cov(np.maximum(x@a+b,0).T,bias=True)
            return (c*c).sum()/4
        fd = (energy(w+1e-6*delta)-energy(w-1e-6*delta))/2e-6
        assert_allclose(fd,(delta*energy_gradient(x,w,b)).sum(),rtol=1e-6)

    def test_diagonal_identity(self):
        for scale in (1,5,10):
            x,y,p = task(17,scale)
            z = x-p[1]
            h = hidden(x,start(11,x.shape[1]))
            hc = h-h.mean(0)
            gram = x@x.T
            np.fill_diagonal(gram,0)
            assert_allclose(gram@hc,z@(z.T@hc)+(scale**2/N-8)*hc,atol=1e-11)

    def test_paired_fit_normal_equations(self):
        rng = np.random.default_rng(71)
        h = rng.normal(size=(32,5))
        a = rng.normal(size=(4,32,5))
        v = rng.normal(size=5)
        new,c,_ = paired_readout(h,a,v,.2,ridge=0)
        residual = a@new+c-(h@v+.2)
        assert_allclose(residual.mean(),0,atol=1e-12)
        assert_allclose(a.reshape(-1,5).T@residual.ravel(),0,atol=1e-11)

    def test_reproduction(self):
        for file,n in [('history.tsv',800),('edits.tsv',1120),
                       ('validation.tsv',288),('diagonal.tsv',384)]:
            rows = load(file)
            self.assertEqual(len(rows),n)
            self.assertEqual(len({(r['code'],r['scale'],r['seed'],r['mode'],r.get('step'))
                                  for r in rows}),n)
        x,y,p = task(9401,5)
        net = next(checkpoints(x,y,9401,'no_self',checks=(256,)))[1]
        stored = next(r for r in load('diagonal.tsv') if r['seed']==9401 and
                      r['mode']=='no_self' and r['scale']==5 and r['code']=='simplex')
        for k,v in behavior(x,y,p,net).items():
            assert_allclose(v,stored[k],rtol=2e-6,atol=1e-8)


if __name__=='__main__':
    unittest.main()
