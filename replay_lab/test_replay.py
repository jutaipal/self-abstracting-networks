"""Standalone checks for the comparison. Supplied trial files are also audited."""
from pathlib import Path
import unittest
import experiment as e
from experiment import HERE,deep
import check
import gradient as g
import project
import pandas as pd
import numpy as np


class IndependentTests(unittest.TestCase):
    def test_projection(self):
        x,a,*_ = e.data(12421,'mixed')
        p = project.projector(x,a)
        np.testing.assert_allclose(p,p.T,atol=1e-12)
        np.testing.assert_allclose(p@p,p,atol=1e-12)
        np.testing.assert_allclose((a-x)@p,0.,atol=1e-11)
        self.assertGreater(g.retention(x,a,p),.8)
        net = deep.start(541,len(p))
        net[0][0][:] = p@net[0][0]
        for b in a:
            np.testing.assert_allclose(deep.forward(x,net)[1],deep.forward(b,net)[1],atol=1e-11)

    def test_partitions(self):
        x,a,y,vx,vy,tx,t,r = e.data(12006,'nested')
        q = project.projector(x,a)
        allrows = np.vstack([x,vx,tx[:96]])@q
        self.assertEqual(len(np.unique(allrows.round(7),axis=0)),256)
        self.assertEqual(r.sum(),24)
        np.testing.assert_allclose(tx@q,np.tile(tx[:96]@q,(4,1)),atol=1e-10)
        self.assertEqual(sum(r[:96]),6)

    def test_schedules(self):
        for name,s in check.SCHEDULE.items():
            if name!='cold':
                self.assertAlmostEqual(s@s,.14)
        self.assertEqual(check.SCHEDULE['up'][-1],check.SCHEDULE['reorder'][-1])

    def test_mask(self):
        rng = np.random.default_rng(90)
        m = rng.random((32,32))<.2
        s = e.swap_edges(m,960)
        for axis in (0,1):
            np.testing.assert_array_equal(m.sum(axis),s.sum(axis))
        self.assertFalse(np.array_equal(s,m))
        self.assertEqual(e.targets(np.ones((2,4)))[0,1],6)

    def test_analytic(self):
        z = np.random.default_rng(3).normal(size=(400,9))
        u = np.ones(9)/3
        s = e.shift(z,u,.5,'closed')
        score = np.maximum(z+s[:,None]*u,0)@u
        init = np.maximum(z,0)@u
        bound = 3*init.std()
        np.testing.assert_allclose(s,np.clip(.5*(score-init.mean()),-bound,bound),atol=1e-12)

    def test_zero_gain_is_normal_training(self):
        x,_,y,*_ = e.data(12005,'mixed')
        net = deep.start(774,x.shape[1])
        a = e.train_block(net,x,y)
        b = g.block(net,x,y,None,0.,0.)
        for ai,bi in zip(a,b):
            for av,bv in zip(ai,bi):
                np.testing.assert_allclose(av,bv,atol=1e-13,rtol=1e-13)

    def test_readout_scope(self):
        x,_,y,*_ = e.data(12029,'mixed')
        net = deep.start(775,x.shape[1])
        before = [v.copy() for pair in net for v in pair]
        e.update(net,x,y,np.ones(32)/np.sqrt(32),1.5,0.,'iterate')
        after = [v for pair in net for v in pair]
        for a,b in zip(before[:-2],after[:-2]):
            np.testing.assert_array_equal(a,b)
        self.assertGreater(np.linalg.norm(after[-2]-before[-2]),0.)

    def test_blend_and_kernel(self):
        m,t = np.zeros(7),np.ones(7)
        for y,w in ((.3,.3),(-1.,0.),(2.,1.)):
            self.assertAlmostEqual(e.mix_weight(m,t,y*t),w)
        x,_,y,v,*_ = e.data(12103,'mixed')
        f = project.quadratic(x,y,v)
        np.testing.assert_allclose(project.quadratic(x,y+3.,v),f+3.,atol=1e-10)

    def test_high_retention_can_lose_a_rare_feature(self):
        rng = np.random.default_rng(2026)
        x = rng.normal(size=(240,12))
        x[:,-1] = 0.
        x[:5,-1] = 1.
        a = np.stack([x,x])
        a[0,0,-1] = 0.
        q = project.projector(x,a)
        self.assertGreater(g.retention(x,a,q),.99)
        np.testing.assert_allclose((x@q)[:,-1],0.,atol=1e-11)

    def test_files(self):
        for panel,first,arms,tasks in [('trials',12001,41,3),('projection',12101,31,3),
                                       ('check',12201,None,5),('gradient',12401,19,6),
                                       ('residual',12501,16,3)]:
            d = pd.read_csv(HERE/(panel+'.tsv'),sep='\t')
            self.assertSetEqual(set(d.seed),set(range(first,first+24)))
            self.assertEqual(len(d.task.unique()),tasks)
            self.assertFalse(d.duplicated(['task','arm','seed']).any())
            self.assertTrue(np.isfinite(d.mse).all())
            self.assertTrue((d.groupby(['task','arm']).size()==24).all())
            if arms:
                self.assertEqual(len(d),24*tasks*arms)
            else:
                self.assertEqual(len(d),2400)
            if 'ordinary' in d:
                np.testing.assert_allclose(d.mse,(d.rare+15*d.ordinary)/16)
                self.assertTrue(d.matrix_weight.between(0,1).all())
            else:
                self.assertTrue(d.accuracy.dropna().between(0,1).all())
                self.assertTrue((d.rare.isna()!=d.accuracy.isna()).all())

    def test_prior_example(self):
        from compile_rules import example
        c,x,truth,_ = example()
        self.assertEqual(c.clauses.shape,(2,4))
        self.assertAlmostEqual(np.mean((c(x)-truth@[2.,-3.])**2),.004832691127,places=6)


if __name__=='__main__':
    unittest.main()
