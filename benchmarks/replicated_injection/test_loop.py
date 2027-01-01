import unittest
import numpy as np
from fractions import Fraction as F
from decimal import Decimal, localcontext
from loop_check import tanh_bounds,check,verify

PARAM=dict(alpha=.5,beta=0.,gamma=1.,reaction="tanh_diff")


class Loop(unittest.TestCase):
    def test_interval(self):
        points=[0.,1.e-24,1.,-32.,31.9999,32.001,100.,-100.]
        points.extend(np.random.default_rng(5701).uniform(-42.,42.,200))
        with localcontext() as ctx:
            ctx.prec=90
            for value in points:
                a,b=tanh_bounds(value)
                ex=(2*Decimal(float(value))).exp()
                target=F((ex-1)/(ex+1))
                self.assertLessEqual(a,target)
                self.assertLessEqual(target,b)
                self.assertLess(float(b-a),2.e-18)

    def test_local_and_global(self):
        # For one node the exact state is tanh(1). There is no feedback.
        true=np.tanh(1.)
        state=true+.001
        g=check([[0.]],[1.],[state],**PARAM)
        self.assertEqual(g.scope,"global")
        self.assertTrue(.001-1.e-15 < float(g.state_error) < .001+1.e-15)
        self.assertFalse(check([[0.]],[1.],[state],radius=F(1,10000),**PARAM).accepted)
        self.assertEqual(check([[0.]],[1.],[state],radius=F(1,100),**PARAM).scope,"local")
        # A locally contractive equilibrium can have other equilibria.
        self.assertFalse(verify([[3.]],[0.],[0.],**PARAM).accepted)

    def test_weighted(self):
        m=[[0.,4.],[.1,0.]]
        self.assertFalse(verify(m,[0,0],[0,0],**PARAM).accepted)
        v=verify(m,[0,0],[0,0],weights=[4,1],**PARAM)
        self.assertEqual(v.scope,"global")
        self.assertEqual(v.q,F(1,2))

    def test_reject_counterexample(self):
        m=[[.98,.02],[.02,.98]]
        v=verify(m,[0.,0.],[0.,0.],alpha=1.01,beta=0.,gamma=1.,reaction="tanh_diff")
        self.assertFalse(v.accepted)
        self.assertEqual(v.residual,0)
        self.assertGreater(v.q,1)

    def test_invalid(self):
        for a in [float("nan"),float("inf")]:
            with self.assertRaises(ValueError):
                check([[a]],[0],[0],**PARAM)
        with self.assertRaises(ValueError):
            check([[1]],[0],[0],weights=[0],**PARAM)
        with self.assertRaises(ValueError):
            check([[1]],[0],[0],reaction="unimplemented",alpha=0.,beta=0.,gamma=0.)
