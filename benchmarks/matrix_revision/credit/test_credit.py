import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from predictive import WARM, centre, deletion, solve, fit_new
from experiment import evaluate, PILOT
from fog_cases import Setting, generate, evaluate as original
from run import task


class TestCredit(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(117)
        self.x = r.standard_normal((21,5))
        self.x[:,4] = self.x[:,0]
        self.y = r.standard_normal((21,3))
        self.p = Setting("check",n=100,families=4,satellites=3)
        self.train,self.val,_,self.k,*_ = generate(3991,self.p)

    def test_loo_both_deletions(self):
        h,y = centre(self.x),centre(self.y)
        penalty = np.linspace(.001,.01,h.shape[1])
        full,diff = deletion(h,y,*solve(h,y,penalty))
        for j in range(-1,h.shape[1]):
            keep = np.arange(h.shape[1])!=j
            aug = np.column_stack((np.ones(len(h)),self.x[:,keep]))
            cost = np.diag(np.r_[0,len(h)*penalty[keep]])
            total = 0.
            for i in range(len(h)):
                rest = np.arange(len(h))!=i
                z = aug[rest]
                b = np.linalg.solve(z.T@z+cost,z.T@self.y[rest])
                total += np.sum((self.y[i]-aug[i]@b)**2)
            self.assertAlmostEqual(total,full if j<0 else full+diff[j],places=8)

    def test_old_metrics(self):
        modes = ("all_joint","all_gate","soft_gate")
        old = {r["mode"]:r for r in original(3992,self.p)}
        for r in evaluate(3992,self.p,modes):
            ref = old[r["mode"]]
            for a,b in [("excess","excess"),("r2","r2"),("overall","intervention_skill"),
                        ("known","known_skill"),("hidden","hidden_skill"),("null_mse","null_mse")]:
                self.assertAlmostEqual(r[a],ref[b],places=10)
            self.assertAlmostEqual(r["net"],r["hidden"]-4*r["null_mse"]/r["weak_power"],places=10)

    def test_symmetry(self):
        x,u,y = self.train
        idx = np.random.default_rng(8).permutation(x.shape[1])
        for mode in ("recur","symmetric"):
            order = idx if mode=="symmetric" else np.r_[np.arange(self.k),idx[idx>=self.k]]
            w,b,o = fit_new(mode,(x[:,order],u[:,order],y),self.val,self.k,1.)
            ww,bb,oo = fit_new(mode,self.train,self.val,self.k,1.)
            for left,right in ((w,ww[order]),(b,bb[order]),(o,oo)):
                np.testing.assert_allclose(left,right,atol=1e-8,rtol=1e-8)

    def test_no_validation_or_test_required(self):
        for mode in ("recur","symmetric","head_press","staged_press")+WARM:
            a = fit_new(mode,self.train,None,self.k,1.)
            b = fit_new(mode,self.train,self.val,self.k,1.)
            for z,zz in zip(a,b):
                np.testing.assert_array_equal(z,zz)

    def test_directional_difference_converges(self):
        x,u,y = self.train
        v = np.random.default_rng(40).normal(size=x.shape)
        def value(t):
            w,b,o = fit_new("recur",(x+t*v,u,y),None,self.k,1.,steps=3)
            return np.r_[w,b.ravel(),o]
        def slope(t):
            return (value(t)-value(-t))/(2*t)
        a,b = slope(1e-5),slope(5e-6)
        self.assertTrue(np.linalg.norm(a)>0)
        np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-4)

    def test_missing_and_null(self):
        miss = next(evaluate(3993,PILOT[5],("recur",)))
        self.assertLessEqual(miss["recovered"],2)
        null = next(evaluate(3993,PILOT[6],("recur",)))
        self.assertIsNone(null["net"])
        self.assertEqual(null["weak_power"],0.)

    def test_linux_panel(self):
        from search import SEARCH, ARMS
        from report import report
        from run import run
        from contextlib import redirect_stdout
        import io
        import zipfile
        self.assertEqual(len(SEARCH),39)
        self.assertEqual(len(set(p.case for p in SEARCH)),39)
        self.assertEqual(len(set(ARMS)),21)
        self.assertEqual(len([p for p in SEARCH if p.tau==1.65 and p.case!="missing"
                              and not (p.null or p.permute)]),30)
        with tempfile.TemporaryDirectory() as path,redirect_stdout(io.StringIO()):
            out = Path(path)
            run(out,1,[self.p],3988,1,ARMS)
            report(out)
            report(out,partial=True)
            with zipfile.ZipFile(out/"credit_results.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.read("raw.tsv").splitlines()),len(ARMS)+1)
            with self.assertRaises(ValueError):
                run(out,1,[self.p],3989,1,ARMS)

    def test_replay_resume(self):
        with tempfile.TemporaryDirectory() as path:
            args = (Path(path),self.p,3994,("recur",))
            self.assertTrue(task(*args))
            self.assertFalse(task(*args))
            first = json.loads(next(Path(path).glob("*.json")).read_text())[0]
            second = next(evaluate(3994,self.p,("recur",)))
            first.pop("seconds")
            second.pop("seconds")
            self.assertEqual(first,second)


if __name__=="__main__":
    unittest.main()
