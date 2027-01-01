"""Counterchecks on the physical and information-theoretic claims."""
from itertools import product
import json
import unittest
import numpy as np
from bench import OUT,N,NORMALS,TEST,EPS,rows
from particles import CASES,sample,scatter,flux
from score import response,visible
from cost import compile_rule,partitions
from receiver import receive,transmit


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((OUT/"plan.json").read_text())

    def test_observer_equivalence(self):
        plan = self.plan["phase"]
        r = np.exp(1j*np.arange(-5.,5.,.3))
        l = np.exp(1j*(.23+np.arange(len(r))*.07))
        x = (l*r.conjugate()).real
        p = (l*r.conjugate()*np.exp(-.2j)).real
        # Check all 3,280 possible words on fresh phases, including actions after actions.
        worst = 0.
        for k in range(8):
            for word in product("WCS",repeat=k):
                actual = response(l,r,word,"repeat")
                predicted = visible(p,x,plan["a"],plan["b"],word,"repeat")
                worst = max(worst,np.max(abs(actual-predicted)))
        self.assertLess(worst,1e-12)

    def test_pulse_optimum(self):
        # On the uniform population the change is 1-cos(k*delta).
        # Independently integrate the calibration records instead.
        t = np.loadtxt(OUT/"passive.tsv",skiprows=1)
        z = t[:,1]+1j*(t[:,0]-np.cos(.2)*t[:,1])/np.sin(.2)
        def gap(word):
            j = 0
            indices = [0,0,0]
            for op in word:
                if op=="W":
                    indices = [i+1 for i in indices]
                if op=="C":
                    indices[2] *= -1
                    if j==0:
                        indices[1] *= -1
                    j += 1
            changes = np.array([np.mean(((z*np.exp(.2j*i)).real-z.real)**2) for i in indices])
            return np.diff(np.sort(changes)).min()
        best = max(gap(word) for word in product("WC",repeat=7))
        # Shorter words including sham also admitted.
        best = max(best,max(gap(word) for k in range(7) for word in product("WC",repeat=k)))
        self.assertAlmostEqual(best,self.plan["phase"]["gap"])

    def test_flux_and_conservation(self):
        rng = np.random.default_rng(75990)
        for signs in CASES:
            v = sample(rng,signs)
            c = v.T@v/N
            np.testing.assert_equal(c.diagonal(),np.ones(3))
            np.testing.assert_equal(c[np.triu_indices(3,1)],signs/4)
            for _ in range(3):
                u = scatter(v,rng)
                np.testing.assert_allclose(u.sum(axis=0),v.sum(axis=0),rtol=0,atol=1e-9)
                self.assertAlmostEqual(np.sum(v*v),np.sum(u*u),places=8)
                v = u

    def test_normal_search(self):
        n = np.array([NORMALS[j] for j in TEST])
        a,b,c = n.T
        q = 1+(CASES@np.array([a*b,a*c,b*c]))/(2*(a*a+b*b+c*c))
        gap = np.min(np.diff(np.sort(q,axis=0),axis=0),axis=0)
        optimum = self.plan["gas"]
        self.assertAlmostEqual(gap.max(),optimum["gap"])
        self.assertAlmostEqual(gap[TEST.index(optimum["sensor"])],gap.max())
        self.assertGreater(gap.max(),2*EPS)

    def test_transfer(self):
        p = self.plan["gas"]
        rule,keys = compile_rule(p)
        self.assertEqual(len(rule),22)
        rng = np.random.default_rng(75991)
        for s,b,y in zip(CASES,keys,p["predicted"]):
            self.assertEqual(len(b),3)
            for e in (-EPS,0,EPS):
                self.assertEqual(transmit(rule,p["normal"],y+e),b)
            directions = rng.normal(size=(24,3))
            direct = flux(sample(rng,s),directions)
            np.testing.assert_allclose(receive(rule+b,directions),direct,rtol=0,atol=1e-11)

    def test_budget(self):
        self.assertEqual(len(set(partitions(8))),4140)
        results = [float(q["min_worst_error"]) for q in rows("frontier.tsv") if q["task"]=="all"]
        np.testing.assert_allclose(results,[.5,6/17,.25,0],atol=1e-12,rtol=0)
        extra = rows("crossings.tsv")
        self.assertEqual(len(extra),8)
        for r in extra:
            self.assertAlmostEqual(float(r["crossing"])/float(r["other"]),np.sqrt(2))
            self.assertLess(float(r["max_pressure_change"]),1e-11)


if __name__=="__main__":
    unittest.main()
