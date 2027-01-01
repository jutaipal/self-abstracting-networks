"""Check numerical equivalence, data isolation and the conditional-null boundary."""
import itertools
import unittest
import numpy as np
from reflection import upper_p
from pwm_predict import scan,control_bank,raw_network,prediction_menu


class Boundaries(unittest.TestCase):
    def test_count_signs(self):
        mass=np.array([.1,1.,1.,3.,.5,2.,1.,.25])
        directions=np.array(list(itertools.product([-1.,1.],repeat=len(mass)))).T
        p=upper_p(mass[:,None]*directions)
        for cutoff in np.unique(p):
            self.assertLessEqual(np.mean(p<=cutoff),cutoff+1.e-14)
        np.testing.assert_equal(upper_p(np.zeros((4,2))),np.ones(2))
        # Eight identical replicates per observation must not be treated
        # as eight independent signs.
        duplicates=np.repeat(mass[:,None]*directions,8,axis=0)
        self.assertGreater(np.mean(upper_p(duplicates)<=.05),.05)
        np.testing.assert_allclose(upper_p(duplicates.reshape(8,8,-1).sum(1)),p)

    def test_scan_equivalence(self):
        import torch
        from torch.nn import functional as F
        g=np.random.default_rng(551)
        x=g.integers(0,4,size=(13,56),dtype=np.uint8)
        f=g.normal(size=(27,4,16)).astype("f")
        f=np.concatenate([f,f[:,::-1,::-1]])
        for filt in (f,control_bank(f,53)):
            a=F.one_hot(torch.as_tensor(x,dtype=torch.long),4).float().transpose(1,2)
            conv=F.conv1d(a,torch.as_tensor(filt))
            expected=conv.reshape(13,2,27,-1).amax((1,3)).numpy()
            np.testing.assert_allclose(scan(x,filt),expected,rtol=1.e-5,atol=2.e-6)
            np.testing.assert_allclose(scan(3-x[:,::-1],filt),expected,rtol=1.e-5,atol=2.e-6)

    def test_no_test_input_feedback(self):
        g=np.random.default_rng(651)
        x=g.integers(0,4,size=(228,48),dtype=np.uint8)
        y=g.normal(size=(192,3))
        val=g.normal(size=(24,3))
        f=g.normal(size=(33,4,16)).astype("f")
        f=np.concatenate([f,f[:,::-1,::-1]])
        def fit(a):
            nn,loss,h=raw_network(a,y,188,epochs=2,width=8)
            menu,info,order=prediction_menu(scan(a,f),f,y,val,nn,188,permutations=19)
            return nn,loss,h,menu,info,order
        a=fit(x)
        alt=x.copy()
        alt[216:]=0
        b=fit(alt)
        self.assertEqual(a[1:3],b[1:3])
        self.assertEqual(a[4],b[4])
        np.testing.assert_array_equal(a[5],b[5])
        for method in a[3]:
            np.testing.assert_array_equal(a[3][method][:216],b[3][method][:216])
        self.assertGreater(np.max(np.abs(a[0][216:]-b[0][216:])),1.e-6)


if __name__=="__main__":
    unittest.main()
