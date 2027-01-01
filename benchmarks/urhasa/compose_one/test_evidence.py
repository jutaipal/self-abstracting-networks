import unittest
import numpy as np
from terrain import coefficients, experiments, trials, nested_truth, oracle, witnesses
from sources import plan, CAL, TEST
from infer import posteriors,features,observe,fit_red,mix


class Independent(unittest.TestCase):
    def test_negation_on_free_polynomials_and_numbers(self):
        from memory import NATIVE
        from san.hasa.urhasa.arithmetic import generators
        for x in (*generators(1), 17, np.array([-4.,0.,3.])):
            self.assertTrue(np.all(NATIVE.evaluate(('neg',0),x)+x==x-x))

    def test_source_records(self):
        from compare import direct
        record = [dict(accepted=True,sc_specs=[('lin',(0,),1),('pair_prod',(0,1),1)])]
        x = np.array([[1,2,3],[-3,1,0]])
        expected = direct(dict(evidence=record),x)
        self.assertTrue(np.array_equal(expected,direct(dict(learned=record),x)))
        self.assertTrue(np.array_equal(expected,direct(dict(learned=record,evidence=record),x)))
        with self.assertRaises(ValueError):
            direct(dict(learned=record,evidence=[]),x)

    def test_oracle(self):
        seen = set()
        atoms = set()
        for s,abc,_ in plan():
            t = trials()
            co = coefficients(abc,t)
            assert np.all(abs(co[:,13])==1)
            ts = set(map(tuple,co*co[:,13:14]))
            self.assertFalse(seen & ts)
            seen.update(ts)
            for a,b,c in abc:
                atom = tuple(sorted([a*c,b*c]))
                self.assertNotIn(atom,atoms)
                atoms.add(atom)
            grid = experiments(s).reshape(-1,3)
            self.assertEqual(len(grid),len(np.unique(grid,axis=0)))
            self.assertTrue(np.array_equal(features(grid)@co.T,oracle(abc,t,grid)))
            points = witnesses(s)
            u,v,w = nested_truth(abc,t,points)
            for i in range(0,len(t),7):
                joined = np.column_stack([u[:,i],points[:,3:]])
                self.assertTrue(np.array_equal(w[:,i],oracle(abc,t[i:i+1],joined)[:,0]))
        self.assertFalse(set(CAL)&set(TEST))

    def test_no_cross_task_pooling(self):
        values,mass,answers = np.array([9,9,17]),np.array([.4,.2,.4]),np.array([9,17,83])
        f,h = posteriors(values,mass,answers)
        for j,y in enumerate(answers):
            a,b = posteriors(values,mass,np.array([y]))
            self.assertTrue(np.array_equal(a[0],f[j]) and np.array_equal(b[0],h[j]))
        self.assertEqual(f[2].sum(),0)
        self.assertTrue(np.allclose(h[0],[2/3,1/3,0]))
        self.assertEqual(len(set(observe(values,'bit'))),1)

    def test_mixer_against_grid(self):
        rng = np.random.default_rng(747)
        records = []
        for s in range(4):
            a,b = rng.random((2,32,7))
            y = np.eye(7)[rng.integers(7,size=32)]
            records.append((s,[(a/a.sum(1)[:,None],b/b.sum(1)[:,None],y,np.ones(32)/32)]))
        mx,_ = fit_red(records)
        objectives = []
        for alpha in np.arange(41)/40:
            errs = [np.mean(np.sum(((1-alpha)*a+alpha*b-y)**2,axis=1))
                    for _,[(a,b,y,weights)] in records]
            objectives.append(.65*np.mean(errs)+.35*max(errs))
        self.assertEqual(mx.alpha_star,np.argmin(objectives)/40)
        a,b,*_ = records[0][1][0]
        self.assertEqual(mix(mx,a,b).shape,a.shape)
        with self.assertRaises(ValueError):
            mix(mx,a,b.T)
        self.assertTrue(np.allclose(mix(mx,a,b),(1-mx.alpha_star)*a+mx.alpha_star*b))


if __name__=='__main__':
    unittest.main()
