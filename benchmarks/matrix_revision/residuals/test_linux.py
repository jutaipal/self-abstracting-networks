import unittest
from linux_panel import *


class TestLinux(unittest.TestCase):
    def test_no_group_matches_dual_joint(self):
        x,noise,_,_,shuffle,_=design(10970)
        x=x[:256]-x[:256].mean(0)
        y=120*x[:,:1]+.3*x[:,12:13]+noise[:256]
        y=y-y.mean(0)
        torch.testing.assert_close(merge_weights(x,y,shuffle,False),model(x,y,"dual_joint"),
                                   atol=1e-8,rtol=1e-8)
    def test_nested_arms(self):
        self.assertEqual(len(set(MODES)),11)
        self.assertEqual(len(set(GRID)),24)
        self.assertEqual(len(MODES)*len(GRID)*COUNT,25344)
        for j in range(K,2*K):self.assertEqual(A[j].sum(),6)
        for j in range(2*K,4*K):self.assertEqual(A[j].sum(),2)
    def test_control_and_replay(self):
        p=design(10979,True)
        q=design(10979,True)
        for x,y in zip(p[:5],q[:5]):torch.testing.assert_close(x,y,rtol=0,atol=0)
        self.assertTrue(torch.equal(p[3][:,:,:K],torch.zeros_like(p[3][:,:,:K])))
        self.assertFalse(torch.equal(p[0][:1024],p[2]))
        left=assess(10979,256,"overlap",p)
        right=assess(10979,256,"overlap",q)
        for l,r in zip(left,right):
            l.pop("seconds")
            r.pop("seconds")
            self.assertEqual(l,r)
    def test_differentiable(self):
        x,noise,*_=design(10976)
        x=x[:128]-x[:128].mean(0)
        y=120*x[:,:1]+x[:,12:13]+noise[:128]
        x.requires_grad_()
        z=merge_weights(x,y-y.mean(0),torch.arange(M))
        grad,=torch.autograd.grad(z.square().sum(),x)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.norm().item(),0.)
