"""Numerical identities, intervention checks and optimiser gradient tests."""
from pathlib import Path
import csv
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import ndtr

import core
import edit
import grow


class Checks(unittest.TestCase):
    def test_signed_axes_and_thresholds(self):
        _,_,_,(u,t,a,_) = core.data(37)
        net = u,-t,a,np.zeros(len(u)),np.zeros(1)
        z,knots = core.extract(net,6)
        dots = u.T@z
        order = np.argmax(abs(dots),axis=0)
        assert_allclose(abs(dots),np.eye(6)[:,order],atol=1e-12)
        assert_allclose(knots, (t[:,None]*dots).sum(0), atol=1e-12)

    def test_split_and_scaling(self):
        w,b,v,c,d = core.init(12,8,141)
        b[:] = np.arange(8)*.12
        net = w,b,v,c,d
        copies = (np.column_stack((w*4,w)),np.r_[b*4,b],np.r_[v/8,v/2],c,d)
        x = np.random.default_rng(2).normal(size=(15,12))
        assert_allclose(core.predict(x,net),core.predict(x,copies),atol=1e-12)
        assert_allclose(core.curvature(net),core.curvature(copies),atol=1e-12)

    def test_second_difference_of_smoothed_layer(self):
        net = core.init(7,8,923)
        net[1][:] = np.arange(8)/9
        u,t,a = core.canonical(net)
        def smooth(x):
            s = x@u-t
            return (s*ndtr(s)+core.phi(s))@a
        v = np.arange(7)/9
        h = 1e-4
        fd = (smooth(h*v)+smooth(-h*v)-2*smooth(0*v))/h**2
        assert_allclose(fd,v@core.curvature(net)@v,atol=1e-7)

    def test_blind_spot(self):
        net = (np.array([[1.,-1.]]), -np.ones(2), np.array([1.,-1.]),
               np.zeros(1),np.zeros(1))
        assert_allclose(core.curvature(net),0.,atol=1e-14)
        assert_allclose(core.predict(np.array([[-2.],[0.],[.5],[2.]]),net),[-1,0,0,1])

    def test_interventions(self):
        for case in ('orthogonal','tied','overlap'):
            _,_,test,truth = core.data(44,case)
            u,t,a,_ = truth
            net = u,-t,a,np.zeros(len(u)),np.zeros(1)
            values = core.score(net,test,truth)
            assert_allclose(values,[0,1,1,1,1,1,0]+[1]*6,atol=1e-12)

    def test_profiled_gradient(self):
        rng = np.random.default_rng(3)
        tr = rng.normal(size=(61,5)),rng.normal(size=61)
        net = core.init(5,4,738)
        net[1][:] = np.arange(4)*.11

        def check(fun,x0,**kwargs):
            _,grad = fun(x0)
            for _ in range(6):
                v = rng.normal(size=len(x0))
                h = 1e-6
                fd = (fun(x0+h*v)[0]-fun(x0-h*v)[0])/(2*h)
                assert_allclose(fd,grad@v,atol=1e-6)
            from types import SimpleNamespace
            return SimpleNamespace(x=x0,nit=0)
        with patch('edit.minimize',side_effect=check):
            edit.polish(tr,net)

    def test_path_uses_only_training_residuals(self):
        tr,va,_,_ = core.data(29,n=120)
        a = list(grow.path(tr,va,limit=3,steps=4))
        b = list(grow.path(tr,(va[0],-va[1]),limit=3,steps=4))
        self.assertEqual([len(m[1]) for _,m,_ in a],[1,2,3])
        for (_,p,_),(_,q,_) in zip(a,b):
            for u,v in zip(p,q):
                assert_allclose(u,v)

    def test_rows(self):
        for name,n in [('nonlinear',720),('digits',360),('scarcity',200)]:
            with Path(__file__).with_name(name+'.tsv').open() as f:
                rows = list(csv.DictReader(f,delimiter='\t'))
            self.assertEqual(len(rows),n)
            self.assertEqual(len({(r['case'],r['seed'],r['method']) for r in rows}),n)
            self.assertTrue(all(np.isfinite(float(r['risk'])) for r in rows))


if __name__=='__main__':
    unittest.main()
