"""Run with the repository root on PYTHONPATH."""
import unittest
import numpy as np
from san.hasa.math_graph_projector import UniversalMathGraphProjector
from san.hasa.contradiction import Panel, conflicts, Proposal


def pair(first, duplicate=False):
    x = np.repeat(np.arange(first,first+40)/50,2)
    b = np.tile([0.,1.],40)
    return Panel(x, np.stack([b,b] if duplicate else [b],axis=1), b*x**2)


class StageTests(unittest.TestCase):
    def setUp(self):
        self.proj = UniversalMathGraphProjector()
        self.fit = self.proj.fit_contradictions

    def test_closed_intervals_and_three_states(self):
        p = Panel([0,0,1,1,1],np.empty((5,0)),[0,2,0,3,6])
        w, = conflicts(p,1.)
        self.assertEqual((w.x,w.minimum_states),(1.,3))
        self.assertEqual(self.fit(p,pair_empty(10),error=1.).status,"unresolved")

    def test_exact_admissibility(self):
        a = Proposal((0,), (0.,1.),.5,1)
        self.assertEqual(a.compatible(.5),(0,1))
        self.assertEqual(a.compatible(2),())
        with self.assertRaises(ValueError):
            a.compatible(float("nan"))

    def test_no_conflict(self):
        p = pair(0)
        q = Panel(p.x,p.controls,p.x)
        self.assertEqual(self.fit(q,pair(60),error=1e-9).status,"no_conflict")

    def test_hiding_does_not_predict(self):
        r = self.fit(pair_empty(1),pair_empty(60),error=1e-9)
        self.assertEqual(r.status,"unresolved")
        self.assertTrue(len(r.witnesses))
        self.assertIsNone(r.design([(0,1)],radius=0,seed=1))
        with self.assertRaises(ValueError):
            r.predict_all([[1.]])

    def test_impossible_confirmation(self):
        t = pair(60)
        bad = Panel(t.x,1-t.controls,t.y)
        r = self.fit(pair(1),bad,error=1e-9)
        self.assertEqual(r.discovery_survivors,2)
        self.assertFalse(r.rivals)

    def test_alias(self):
        r = self.fit(pair(1,True),pair(60,True),error=1e-9)
        self.assertGreater(len({c.control.columns for c in r.rivals}),1)
        self.assertIsNone(r.design([(0,1),(1,1),(1,1)],radius=.01,seed=9))

    def test_design_no_oracle(self):
        r = self.fit(pair(1),pair(60),error=1e-9)
        self.assertEqual(len(r.rivals),2)
        a = r.design([(0,1)]*2,radius=.025,seed=88)
        self.assertEqual(a,r.design([(0,1)]*2,radius=.025,seed=88))
        self.assertGreater(a.margin,.19)
        x,b = a.settings
        np.testing.assert_allclose(sorted(a.predictions),[(x*b)**2,x*x*b])
        for k,y in enumerate(a.predictions):
            self.assertEqual(a.compatible(y+.024),(k,))
        self.assertIsNone(r.design([(0,1)]*2,radius=.13,seed=88))
        self.assertIsNone(r.design([(0,1)]*2,radius=0,seed=9,feasible=lambda a:a[:,0]>1))
        self.assertTrue(r.design([(0,1)]*2,radius=.01,seed=88,
                                feasible=lambda a:a[:,0]<.8).settings[0]<.8)

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            Panel([1],[[.55]],[2])
        with self.assertRaises(ValueError):
            Panel([1],[[1]],[np.nan])
        with self.assertRaises(ValueError):
            self.fit(pair(1),pair(30),error=.1)
        with self.assertRaises(ValueError):
            self.fit(pair(1),pair(60),error=-1)
        with self.assertRaises(ValueError):
            self.fit(pair(1),pair_empty(60),error=.1)


def pair_empty(first):
    p = pair(first)
    return Panel(p.x,np.empty((len(p.x),0)),p.y)


if __name__=="__main__":
    unittest.main()
