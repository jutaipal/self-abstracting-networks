"""Small positive controls, round trips, pricing, null invariants and text readback."""
from itertools import combinations
import unittest

import numpy as np

from controls import shuffled
from equations import equations
from packet import decode, Reader, subset
from search import path, search, select, synthesize
from translate import as_graph, recover, project_graph_to_math


class Checks(unittest.TestCase):
    def test_subset(self):
        for n in range(2,10):
            for k in range(n+1):
                for js in combinations(range(n),k):
                    text = subset(n,js)
                    rd = Reader(b"")
                    rd.s = text
                    self.assertEqual(rd.subset(n,k),list(js))
                    self.assertEqual(rd.p,len(text))

    def test_all_prefixes(self):
        rng = np.random.default_rng(270103)
        for n in (2,5,8,17):
            w = rng.integers(0,5,(n,n),dtype=np.uint8)
            w[0,0] = 255
            ids = tuple(str(i) for i in range(n))
            for p in search(w):
                for k in range(len(p.graph)):
                    s = p.serialize(w,ids,k)
                    m = decode(s)
                    self.assertEqual(m.ids,ids)
                    np.testing.assert_array_equal(m.adjacency(),w)
                    x = rng.integers(-15,16,size=n)
                    np.testing.assert_array_equal(m.apply(x),x@w)
                    np.testing.assert_array_equal(recover(project_graph_to_math(as_graph(w,m))[1],n),w)

    def test_empty_and_self(self):
        for w in (np.zeros((5,5),np.uint8),np.eye(5,dtype=np.uint8)):
            p,k = select(search(w),4)
            self.assertEqual(k,0)
            s = p.serialize(w,tuple("abcde"),k)
            np.testing.assert_array_equal(decode(s).adjacency(),w)
            for bad in (s+b"\0",s[:-1]):
                with self.assertRaises(ValueError):
                    decode(bad)

    def test_reused_asymmetric_pattern(self):
        w = np.zeros((80,80),np.uint8)
        w[1,4:26], w[3,4:26] = 3,6
        ids = tuple("n"+str(i) for i in range(len(w)))
        ps = search(w)
        p,k = select(ps,1)
        self.assertEqual(k,1)
        self.assertLess(p.math[k]+p.graph[k],min(z.graph[0] for z in ps))
        m = decode(p.serialize(w,ids,k))
        self.assertIn((1,2),m.coefficients())
        np.testing.assert_array_equal(m.adjacency(),w)
        self.assertEqual(len(list(equations(m,["n4"]))),2)
        self.assertEqual(select(ps,.01)[1],0)

    def test_price(self):
        w = np.random.default_rng(270104).integers(0,4,(25,25),dtype=np.uint8)
        ps = search(w)
        prev = float("inf")
        for price in (.01,.5,1,1.125,1.25,1.5,2,4,20):
            p,k = select(ps,price)
            self.assertEqual(price*p.graph[k]+p.math[k],
                       min(price*g+m for q in ps for g,m in zip(q.graph,q.math,strict=True)))
            self.assertLessEqual(p.graph[k],prev)
            prev = p.graph[k]
        self.assertGreater(len(synthesize(ps[0].ratios)[2].history),0)
        with self.assertRaises(ValueError):
            path(w.astype(float),False)

    def test_control_replay(self):
        w = np.random.default_rng(270105).integers(0,4,(15,15),dtype=np.uint8)
        for kind in ("counts","switch"):
            a,s = shuffled(w,kind,270106)
            b,t = shuffled(w,kind,270106)
            self.assertEqual(s,t)
            np.testing.assert_array_equal(a,b)
            self.assertFalse(np.array_equal(w,a))

    def test_nonbilinear(self):
        for expr in ("x0*x1","x0*x2*x3","x0*x4","x0-x1"):
            with self.assertRaises(ValueError):
                recover(expr,2)


if __name__=="__main__":
    unittest.main()
