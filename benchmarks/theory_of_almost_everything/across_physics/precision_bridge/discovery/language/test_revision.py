import unittest
import numpy as np
from san.hasa.revision import Gate, SearchLanguage, RevisionSession, OPS
from san.hasa.contradiction import Panel
from san.hasa.math_graph_projector import UniversalMathGraphProjector


class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def sample(start):
            x = np.repeat(np.arange(start,start+48)/60,2)
            z = np.tile([0.,1.],48)
            return Panel(x,z[:,None],z*x*x)
        cls.d = UniversalMathGraphProjector().fit_contradictions(sample(1),sample(52),error=1e-9)
        cls.box = [(0,2),(0,1)]

    def test_dictionary_reversible(self):
        for macro in (None,)+OPS:
            lang = SearchLanguage(macro)
            words = lang.compile("full")
            data = lang.encode(words)
            self.assertEqual(lang.decode(data,len(words)),(lang,words))
            for damaged in [data[:-1],data+"1","!"]:
                with self.assertRaises(ValueError):
                    lang.decode(damaged,len(words))

    def test_abstraction_is_conditional(self):
        learn = SearchLanguage.abstract
        self.assertIsNone(learn([Gate("cube",1)]*20).macro)
        mixed = [Gate(op,k) for op in OPS for k in (1,2,3,4)]
        self.assertIsNone(learn(mixed).macro)
        for op in OPS:
            a = learn([Gate(op,k) for k in (1,2,3,4)])
            self.assertEqual(a.macro,op)
            self.assertEqual({p.op for p in a.compile() if p.depth==2},{op})

    def test_endpoints_and_monotonicity(self):
        t = np.linspace(0,1,1001)
        for g in SearchLanguage().compile("full"):
            np.testing.assert_array_equal(g(t)[[0,-1]],[0.,1.])
            self.assertTrue(np.all(np.diff(g(t))>=-1e-14))
        with self.assertRaises(ValueError):
            Gate("cube",-8)

    def test_singleton_needs_challenge(self):
        s = RevisionSession(self.d,self.box,mode="old",seed=1)
        self.assertEqual(s.record([1,.5],.5,.01),"provisional")
        self.assertIsNone(s.solution)
        plan = s.propose(.01)
        self.assertEqual(plan.kind,"challenge")
        with self.assertRaises(ValueError):
            s.record([0,0],0,.01)
        with self.assertRaises(ValueError):
            s.propose(.01)
        x,b = plan.settings
        self.assertEqual(s.record(plan.settings,x*x*b,.01),"confirmed")
        self.assertIsNotNone(s.solution)

    def test_reject_new_contradiction(self):
        s = RevisionSession(self.d,self.box,mode="old")
        s.record([1,.5],.5,.01)
        q = s.propose(.01)
        self.assertEqual(s.record(q.settings,12,.01),"incompatible")
        self.assertIsNone(s.propose(.01))

    def test_no_feasible_or_repeated_measurement(self):
        a = RevisionSession(self.d,[(1,1),(.5,.5)])
        self.assertIsNone(a.propose(.01,feasible=lambda z:z[:,0]<0))
        a.record([1,.5],.5,.01)
        self.assertIsNone(a.propose(.01))

    def test_resolution_request(self):
        s = RevisionSession(self.d,[(1,1),(.5,.5)],mode="old")
        q = s.propose_ladder([.01,.125,.1])
        self.assertEqual(q.radius,.1)  # .5 - .25 = .25, touching is not enough
        self.assertTrue(q.guaranteed_split)
        with self.assertRaises(ValueError):
            s.record(q.settings,.25,.125)
        self.assertEqual(s.record(q.settings,.25,.1),"provisional")
        p = RevisionSession(self.d,self.box,mode="old")
        p.record([1,.5],.5,.01)
        self.assertEqual(p.propose_ladder([.1,.01]).radius,.01)
        a = RevisionSession(self.d,self.box)
        for ladder in ([],[np.nan],[1.,-.1]):
            with self.assertRaises(ValueError):
                a.propose_ladder(ladder)
        q = a.propose_ladder([3.,4.])
        self.assertFalse(q.guaranteed_split)
        self.assertEqual(q.radius,3.)

    def test_history_challenge(self):
        s = RevisionSession(self.d,self.box,mode="old",seed=4)
        with self.assertRaises(ValueError):
            s.propose_counterexample(.01)
        s.record([1,.5],.5,.01)
        q = s.propose(.01)
        x,b = q.settings
        s.record(q.settings,x*x*b,.01)
        old = np.array([row[0] for row in s.history])
        np.testing.assert_array_equal(s._challenge(old,True),np.zeros(len(old)))
        u = s.propose_counterexample(.01)
        self.assertGreater(u.score,0.)
        self.assertEqual(s.record(u.settings,100.,u.radius),"incompatible")
        self.assertIsNone(s.solution)

    def test_repeat(self):
        a,b = [RevisionSession(self.d,self.box,seed=42) for _ in range(2)]
        self.assertEqual(a.propose(.025),b.propose(.025))

    def test_refuse_invalid(self):
        with self.assertRaises(ValueError):
            RevisionSession(self.d,[(0,2),(-1,1)])
        s = RevisionSession(self.d,self.box)
        with self.assertRaises(ValueError):
            s.record([1,.1],np.nan,.01)
        with self.assertRaises(ValueError):
            s.propose(-.5)


if __name__=="__main__":
    unittest.main()
