import unittest
import residual_simulation as sim
import residual_power as power
import residual_design as design
import numpy as np


class Tests(unittest.TestCase):
    def test_normal(self):
        self.assertAlmostEqual(power.power(0),.05)
        self.assertAlmostEqual(power.power(-2),power.power(2))

    def test_scales(self):
        w = sim.scales(np.array([[0.,0,0],[1.,1,1],[3.,0,0]]))
        np.testing.assert_allclose(w[0],[0,1,.5,0,0,0])
        np.testing.assert_allclose(w[1],[0,1,.5,0,2/3,0])
        np.testing.assert_allclose(w[2],[0,1,.5,1,8/9,2/3])

    def test_logistic_loss(self):
        rng=np.random.default_rng(9170)
        a,b=rng.normal(size=(2,100))
        p=sim.expit(a+b)
        self.assertTrue((sim.log_gain(a,b,p)>=-1e-12).all())
        self.assertTrue((sim.log_gain(a,b,sim.expit(a))<=1e-12).all())
        np.testing.assert_allclose(sim.log_gain(a,b,1),np.logaddexp(0,-a)-np.logaddexp(0,-a-b),atol=1e-14)

    def test_strands_and_distance(self):
        rng=np.random.default_rng(9170)
        x=rng.integers(0,4,(20,80),dtype=np.uint8)
        q=3-x[:,::-1].copy()
        for i in range(20):
            pos=rng.choice(80,size=i,replace=False)
            q[i,pos]=(q[i,pos]+1)%4
        ref=np.vstack([x,3-x[:,::-1]])
        brute=np.minimum(9,np.count_nonzero(q[:,None]!=ref,axis=2).min(1)).reshape(-1,2).min(1)
        np.testing.assert_array_equal(design.near(q,x),brute)


if __name__=='__main__':
    unittest.main()
