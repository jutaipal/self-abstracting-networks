import unittest
import itertools
import numpy as np
import study
import deep
import mine
import track
import levels
import complement
import path_summary as summary


class ShortcutTests(unittest.TestCase):
    def test_disjoint_relay(self):
        # ReLU(h-c) - ReLU(c-h) + c = h, although the two gates never co-fire.
        x = np.arange(101)[:,None]/50
        net = [(np.ones((1,1)), np.zeros(1)),
               (np.array([[1.,-1.]]),np.array([-.7,.7])),
               (np.array([[1.],[-1.]]),np.array([.7]))]
        record = mine.trace(x,net)
        self.assertFalse(np.any((record[0][1]>0).all(axis=1)))
        d,p = mine.deletion(net,record,0,[0],True)
        np.testing.assert_allclose(d,x,atol=1.e-12)
        np.testing.assert_allclose(mine.path_stats(x,p)[0],1.)
        np.testing.assert_allclose(mine.rewritten(x,net,0,[0],np.ones(1)),x.ravel())

    def test_deletion_and_transport(self):
        x = study.data(19876,'strong')[0][:48]
        m = deep.start(19876,x.shape[1])
        record = mine.trace(x,m)
        for cut in range(3):
            ids = np.array([0,3,15])
            d,p = mine.deletion(m,record,cut,ids,True)
            np.testing.assert_allclose(p.sum(-1),d,atol=1.e-11)
            for k,i in enumerate(ids):
                ablated = mine.rewritten(x,m,cut,[i],np.zeros(1))
                np.testing.assert_allclose(record[2]-ablated,d[:,k],atol=1.e-11)

    def test_gradient(self):
        x = study.data(19870,'weak')[0][:32]
        m = deep.start(19870,x.shape[1])
        record = mine.trace(x,m)
        for cut in range(-1,3):
            h = x if cut<0 else record[0][cut]
            direction = np.random.default_rng(19).normal(size=h.shape)
            jac = complement.path_matrix(m,record,cut)
            if cut>=0:
                np.testing.assert_allclose(jac,mine.derivative(m,record,cut)[0])
            eps = 1.e-8
            fx = lambda z:deep.forward(z,m[cut+1:])[1]
            approx = (fx(h+eps*direction)-fx(h-eps*direction))/(2*eps)
            np.testing.assert_allclose(approx,(jac*direction).sum(1),atol=2.e-6)

    def test_rotation_and_rule_space(self):
        s = np.array(list(itertools.product((-1.,1.),repeat=6)))
        r = np.linalg.qr(np.random.default_rng(7).normal(size=(6,6)))[0]
        x = s@r
        a,b = (s[:,:2]>0).all(1),(s[:,:4]>0).all(1)
        y = 2.*a-3.*b
        m1,m2 = x.T@y/len(x), x.T@(y*y)/len(x)
        u,v = 2*(m2-m1), (16/3)*(m2-2*m1)
        np.testing.assert_allclose(u,r[:2].sum(0),atol=1.e-12)
        np.testing.assert_allclose(v,r[:4].sum(0),atol=1.e-12)
        np.testing.assert_array_equal(x@u>1,a)
        np.testing.assert_array_equal(x@v>3,b)
        q = levels.plane(x,y)
        for z in [u,v]:
            np.testing.assert_allclose(q@q.T@z,z,atol=1.e-12)

    def test_remove_diagonal(self):
        x,y,*_ = study.data(19871,'weak')
        mean,q,base,clean = track.features(x,y)
        f = y-y.mean()
        phi = np.column_stack([f, f*f - np.mean(f*f)])
        g = (x-mean)@(x-mean).T
        np.fill_diagonal(g,0.)
        r = q.T@(x-mean).T@phi
        np.testing.assert_allclose(clean@r,g@phi,atol=1.e-10)
        np.testing.assert_allclose(base,(x-mean)@q)

    def test_gate_fit(self):
        x,y,xt,_,_ = study.data(19872,'strong')
        a = levels.gates(x,y,levels.plane(x,y))
        b = track.extract(x,y)
        np.testing.assert_allclose(levels.predict(xt,a)[0],levels.predict(xt,b)[0],atol=1.e-9)
        null = track.extract(x,np.ones(len(x)),True)
        np.testing.assert_allclose(levels.predict(xt,null)[0],1.)

    def test_saved(self):
        for key,n in [('sources',23040),('edits',5040),('complement',3120),
                      ('levels',1392),('track',1088)]:
            df = summary.load(key)
            self.assertEqual(len(df),n,key)
            self.assertEqual(df.seed.nunique(),16)
            if key=='sources':
                self.assertEqual(df.chosen.sum(),720)
                self.assertEqual(df.eligible.sum(),5760)
            if key=='edits':
                self.assertFalse(df.isna().any().any())


if __name__=='__main__':
    unittest.main()
