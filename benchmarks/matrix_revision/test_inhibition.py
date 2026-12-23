import unittest
import numpy as np
from inhibition import (components,geometry,compensation,unroll,RIDGE)
from inhibition_cases import batch
from learn_inhibition import objective,value_grad


class InhibitionTests(unittest.TestCase):
    def setUp(self):
        self.x,self.y,self.b,self.xt,self.yt,_,_=batch(range(1089,1094),"learn",32)
        self.w=np.tile([.1,.95],(5,1))
        self.a=np.tile([10.,1.],(5,1))

    def test_jacobian(self):
        x,b,w,a=self.x,self.b,self.w,self.a
        j=geometry(x,b,w,a)[2]
        u=np.random.default_rng(75).normal(size=(5,4))
        def f(d):
            return components(x,b,w+d*u[:,1::2],a+d*u[:,::2]).sum(2).reshape(5,-1)
        np.testing.assert_allclose((f(1e-6)-f(-1e-6))/2e-6,(j @ u[:,:,None])[:,:,0],
                                   atol=1e-7)

    def test_soft_dropout_equivalence(self):
        # Directly attenuate feature i, refit the rival's tangent and compare
        # the fractional reduction of the regularised squared residual.
        _,_,j,g=geometry(self.x,self.b,self.w,self.a)
        q=compensation(g)
        rng=np.random.default_rng(67)
        for k in range(len(j)):
            for i in (0,1):
                d=j[k,:,2*(1-i):2*(1-i)+2]
                n=self.x.shape[1]
                design=np.vstack((d,np.sqrt(n*RIDGE)*np.eye(2)))
                for attenuation in rng.uniform(.01,.95,4):
                    y=np.r_[j[k,:,2*i]*self.a[k,i]*attenuation,0.,0.]
                    fit=design @ np.linalg.lstsq(design,y,rcond=None)[0]
                    score=1.-np.sum((y-fit)**2)/np.sum(y*y)
                    self.assertAlmostEqual(score,q[k,i],places=9)

    def test_gradient(self):
        args=("gated",(self.x,self.y,self.b,self.xt,self.yt))
        pars=np.array([-7.,2.,.1,1.7])
        _,grad=value_grad(pars,*args)
        fd=[(objective(pars+1e-5*v,*args)-objective(pars-1e-5*v,*args))/2e-5 for v in np.eye(4)]
        np.testing.assert_allclose(grad,fd,atol=1e-6,rtol=1e-5)

    def test_parent_permutation_and_output_rotation(self):
        theta=np.array([-7.,2.,.1,1.7])
        init=(self.w,self.a)
        u=np.linalg.qr(np.random.default_rng(478).normal(size=(2,2)))[0]
        a,_=unroll(self.x,self.y,self.b,"gated",theta,initial=init,memory=.3)
        b,_=unroll(self.x,self.y @ u,self.b[:,::-1] @ u,"gated",theta,
                   initial=tuple(z[:,::-1] for z in init),memory=.3)
        np.testing.assert_allclose(a,b[:,:,:,::-1],atol=1e-10)

    def test_repeat(self):
        for mode in ("joint","cosine","independent","gated"):
            pars=np.array([-7.,2.,.1,1.7])
            a=unroll(self.x,self.y,self.b,mode,pars)[0]
            b=unroll(self.x,self.y,self.b,mode,pars)[0]
            np.testing.assert_array_equal(a,b)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            unroll(self.x,np.nan*self.y,self.b)
