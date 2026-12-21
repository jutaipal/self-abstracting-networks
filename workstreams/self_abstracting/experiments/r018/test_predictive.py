import unittest
import numpy as np
from predictive import fit, root_derivative


class PredictiveChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18991)
        self.p = rng.normal(size=(60,7))
        self.w = rng.uniform(.1,1,60)

    def test_exact(self):
        p,w = self.p,self.w
        frame = fit(p,w)
        q = frame.basis(p)
        parts = frame.contributions(p)
        np.testing.assert_allclose(q.T@(w[:,None]*q),np.eye(7),atol=1e-12)
        np.testing.assert_allclose(frame.restore(q),p,atol=1e-12)
        np.testing.assert_allclose(parts.sum(1),p.sum(1),atol=1e-12)
        g = parts.T@(w[:,None]*parts)
        np.testing.assert_allclose(g,np.diag(g.diagonal()),atol=1e-11)
        np.testing.assert_allclose(fit(p,np.diag(w)).basis(p),q,atol=1e-12)
        np.testing.assert_allclose(fit(p[:,::-1],w).basis(p[:,::-1]),q[:,::-1],atol=1e-12)
        filt = np.linalg.solve(frame.gram+np.eye(7),frame.gram)
        np.testing.assert_allclose(q@filt@frame.root.sum(1),p@frame.weights(1.),atol=1e-12)

    def test_duplicate(self):
        p = self.p.copy()
        p[:,0] = p[:,1]
        f = fit(p,ridge=1e-4)
        q = f.basis(p)
        np.testing.assert_allclose(f.restore(q),p,atol=1e-10)
        np.testing.assert_allclose(q.T@q+1e-4*f.inverse.T@f.inverse,np.eye(7),atol=1e-8)
        self.assertGreater(np.max(abs(q.T@q-np.eye(7))),.49)

    def test_derivative(self):
        for p in (self.p,np.eye(7)):
            dp = self.p[:len(p)]**2
            lam,v = np.linalg.eigh(p.T@p)
            ds = root_derivative(np.sqrt(lam),v,dp.T@p+p.T@dp)
            f = fit(p)
            dq = (dp-f.basis(p)@ds)@f.inverse
            t = 1e-6
            def basis(x):
                return fit(x).basis(x)
            fd = (basis(p+t*dp)-basis(p-t*dp))/(2*t)
            np.testing.assert_allclose(dq,fd,atol=1e-8)

    def test_torch(self):
        import importlib.util
        if importlib.util.find_spec('torch') is None:
            self.skipTest('PyTorch unavailable')
        import torch
        p = torch.eye(7,dtype=torch.float64,requires_grad=True)
        w = torch.ones(7,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda x,y: fit(x,y,xp=torch).contributions(x),(p,w),fast_mode=True))


if __name__=='__main__':
    unittest.main()
