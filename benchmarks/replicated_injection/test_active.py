import unittest
import numpy as np
from scipy.integrate import quad
from active import Adviser,posterior,expected_gain


class Active(unittest.TestCase):
    def test_quadrature(self):
        x=np.array([[.6,-.3,0.],[.1,-.1,0.],[0.,0.,0.]])
        p=np.array([.4,.35,.25])
        sigma=.22
        def direct(row):
            def integrand(z):
                density=np.exp(-.5*((row-z)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
                post=posterior(p,row[None,:],[z],sigma)
                val=np.mean((x@(post-p))**2)
                return (density@p)*val
            return quad(integrand,-3.,3.,epsabs=1.e-11)[0]
        correct=[direct(row) for row in x]
        np.testing.assert_allclose(expected_gain(x,x,p,sigma),correct,atol=.00004)
        np.testing.assert_allclose(expected_gain(x,x,p,sigma,order=100),correct,atol=.0000001)

    def test_noise_budget_and_no_repeats(self):
        p=np.array([.5,.5,0.])
        x=np.array([[1.,-1.,0.],[.5,-.5,0.],[0.,0.,0.]])
        a=Adviser(x,x,.22)
        called=[]
        def reveal(i):
            called.append(i)
            return x[i,0]
        trace=list(a.measure("gain",p,reveal,2))
        self.assertEqual(len(set(called)),2)
        self.assertEqual(called[0],0)
        self.assertEqual(trace[-1][1][2],0.)
        self.assertGreater(trace[-1][1][0],.99)
        self.assertEqual(len(called),2)

    def test_fixed_predictor_and_affine_invariance(self):
        p=np.array([.5,.25,.25])
        x=np.ones((4,3))
        np.testing.assert_allclose(expected_gain(x,x,p,1.),0.,atol=1.e-14)
        u=np.array([[.1,.2,0.],[.3,-.1,0.]])
        np.testing.assert_allclose(expected_gain(u,u,p,1.),expected_gain(u+4,u-2,p,1.))
        np.testing.assert_allclose(posterior(p,x,[1,2,3,4],.2),p)


if __name__=="__main__":
    unittest.main()
