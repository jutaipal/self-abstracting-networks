"""Unit checks and a prospective negative control for rare recovery."""
import unittest
import numpy as np
from admission import confirm,compete,fit
from skill import audit,energy_skill


class Tests(unittest.TestCase):
    def test_scalar_paradox(self):
        t=np.array([-1.,1.])
        d=np.ones(2)
        self.assertEqual(np.mean((t-d)**2<.5*t*t),.5)
        self.assertEqual(energy_skill(t,d),-1.)
        self.assertEqual(energy_skill(t,t),1.)
        self.assertEqual(energy_skill(t,np.zeros_like(t)),0.)
        self.assertEqual(energy_skill(12*t,12*d),energy_skill(t,d))
        with self.assertRaises(ValueError):
            energy_skill(np.zeros(2),d)

    def test_every_sign_pattern(self):
        # Signal and guesses are collinear. Chance recovery by count is high.
        ids=np.arange(12)
        rare=ids<4
        pred=np.zeros((12,4,2))
        pred[rare]=1.
        truth=pred.copy()
        a=[]
        for i in range(16):
            y=truth.copy()
            y[rare]*=(2*((i>>ids[rare])&1)-1)[:,None,None]
            r=audit(y,pred,rare,~rare)
            a.append([r["calibrated"],r["net_hit"],r["skill"]])
        np.testing.assert_allclose(np.mean(a,axis=0),[.5,0.,-1.])
        # The exact positive control has zero decoy activity.
        self.assertEqual(audit(truth,pred,rare,~rare)["calibrated"],1.)

    def test_magnitude_and_sign(self):
        rng=np.random.default_rng(7460)
        t=rng.normal(size=(64,4,8))
        rare=np.arange(len(t))<48
        d=rng.normal(size=t.shape)
        a=audit(t,d,rare,~rare)
        b=audit(-t,d,rare,~rare)
        self.assertAlmostEqual(a["net_hit"],-b["net_hit"])
        self.assertLess(a["skill"]+b["skill"],0)

    def test_reversible(self):
        y=np.arange(128.)[:,None]
        parent=np.zeros_like(y)
        bad=-y
        v=confirm(parent,bad,y,1)
        self.assertIs(v.apply(parent,bad),parent)
        self.assertTrue(confirm(parent,y,y,1).switch)
        self.assertFalse(confirm(parent,parent,y,1).switch)
        with self.assertRaises(ValueError):
            confirm(parent,0*y+np.nan,y,1)

    def test_block_pool(self):
        rng=np.random.default_rng(864200)
        x=rng.integers(4,size=(5,32))
        widths=np.array([2,3,6,7,8])
        w=8
        filters=np.zeros((len(widths),4,w),dtype=np.float32)
        for f,d in zip(filters,widths):
            start=(w-d)//2
            f[:,start:start+d]=rng.normal(size=(4,d))
        filters=np.concatenate([filters,filters[:,::-1,::-1]])
        z=compete(x,filters,widths)
        np.testing.assert_allclose(z,compete(3-x[:,::-1],filters,widths),rtol=1e-6)
        self.assertTrue(np.all(z.sum(1)<=4.))
        np.testing.assert_allclose(compete(x,filters*0,widths),.4,atol=1e-7)
        np.testing.assert_allclose(z,compete(x[:,:16],filters,widths)+compete(x[:,16:],filters,widths),rtol=1e-6)

    def test_no_test_input_feedback(self):
        rng=np.random.default_rng(8163)
        x=rng.integers(4,size=(316,48),dtype=np.uint8)
        z,u=[rng.normal(size=(len(x),24)) for _ in range(2)]
        filters=rng.normal(size=(48,4,16))
        y=rng.normal(size=(192,3))
        valid=rng.normal(size=(104,3))
        def trial():
            return fit(x,z,u,filters,y,valid,759,epochs=1)
        p,m=trial()
        x[-20:]=0
        z[-20:]=7.
        u[-20:]=-3.
        p2,m2=trial()
        self.assertEqual(m,m2)
        for k in p:
            np.testing.assert_array_equal(p[k][:-20],p2[k][:-20])
        self.assertGreater(np.max(np.abs(p["cnn"][-20:]-p2["cnn"][-20:])),0.)


if __name__=="__main__":
    unittest.main()
