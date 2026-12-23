import unittest
import numpy as np
from shoulder import protect, margins
from routing import route, statistics
from moving import motion
from routing_testbed import data


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(982)

    def test_locality(self):
        for sphere in (False, True):
            for _ in range(12):
                a=self.rng.normal(size=(6,9))
                if sphere:
                    a /= np.linalg.norm(a,axis=0)
                out=protect(a,self.rng.normal(size=a.shape),sphere=sphere)
                self.assertGreaterEqual(margins(a,out).min(),.5-1e-8)
                if sphere:
                    np.testing.assert_allclose(np.linalg.norm(out,axis=0),1.)
        a=np.eye(3)[:,:2]
        w=a+np.array([[0.],[0.],[4.]])
        np.testing.assert_allclose(protect(a,w),w)

    def test_gram_equals_residual(self):
        h,y,b,p=(self.rng.normal(size=s) for s in [(16,6),(16,3),(4,3),(6,4)])
        g,k,c=statistics(h,y,b)
        np.testing.assert_allclose(c-g @ p @ k,h.T @ (y-h @ p @ b) @ b.T/16,atol=1e-12)

    def test_orthogonal_closed_form(self):
        y=np.array([[3.,.4],[-1.,2.]])
        p=route(np.eye(2),y,np.eye(2),np.array([[1,0],[1,1]]),penalty=.1)
        np.testing.assert_allclose(p,[[2.8,0],[0,1.8]])

    def test_batched_and_permuted(self):
        h=self.rng.normal(size=(3,20,7))
        b=self.rng.normal(size=(3,3,2))
        y=self.rng.normal(size=(3,20,2))
        mask=self.rng.integers(0,2,size=(7,3))
        p=route(h,y,b,mask,steps=100)
        for i in range(3):
            np.testing.assert_allclose(p[i],route(h[i],y[i],b[i],mask,steps=100),atol=1e-10)
        q=route(h[:,:,::-1],y,b[:,::-1,:],mask[::-1,::-1],steps=100)
        np.testing.assert_allclose(q[:,::-1,::-1],p,atol=1e-10)
        self.assertTrue((p>=0).all() and (p*(1-mask)==0).all())

    def test_common_motion(self):
        p=np.diag([10.,1.])
        np.testing.assert_allclose(motion(p,np.array([.5,1.5]),np.arange(2),np.ones((2,2))),.5)
        self.assertTrue((motion(0*p,np.array([.5,1.5]),np.arange(2),np.ones((2,2)))==0).all())

    def test_repeat(self):
        for x,y in zip(data(957,"split"),data(957,"split")):
            np.testing.assert_array_equal(x,y)
        with self.assertRaises(ValueError):
            route(np.eye(2),np.eye(2),np.eye(2),np.ones((2,2)),penalty=-1)
