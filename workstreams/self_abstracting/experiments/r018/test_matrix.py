import unittest
import numpy as np
from matrix import geometry, predict, split
from study import sample, evaluate


class Checks(unittest.TestCase):
    def setUp(self):
        self.parts = sample(17990,512,'shared')[0]
        self.g,self.x,self.y,_ = self.parts[0]

    def test_orthogonality(self):
        g,x,y = self.g,self.x,self.y
        a,b,h,r,d,z = geometry(g,x,y)
        l = np.linalg.cholesky(h.T@h)
        q = np.linalg.solve(l,h.T).T
        np.testing.assert_allclose(q.T@q,np.eye(len(l)),atol=1e-12)
        np.testing.assert_allclose(g.T@q,0,atol=1e-12)
        np.testing.assert_allclose(q@(q.T@r),h@(d[:,None]*z),atol=1e-12)
        for j in [0,32,60]:
            other = np.column_stack([g,np.delete(x,j,axis=1)])
            u = x[:,j]-other@np.linalg.lstsq(other,x[:,j],rcond=None)[0]
            np.testing.assert_allclose(u@y/np.linalg.norm(u),z[j],atol=1e-12)
        m,res,_,_,u = split(z)
        np.testing.assert_allclose(m+res,z,atol=1e-14)
        np.testing.assert_allclose((m*res).sum(1),0,atol=1e-12)
        z[5] *= -7
        np.testing.assert_allclose(split(z)[-1][5],u[5],atol=1e-12)

    def test_derivatives(self):
        args = [self.g,self.x,self.y,self.parts[-1][0][:32],self.parts[-1][1][:32]]
        rng = np.random.default_rng(17991)
        delta = [rng.normal(size=a.shape) for a in args]
        def step(t,analytic=False):
            return predict(*(a+t*b for a,b in zip(args,delta)),analytic=analytic)
        np.testing.assert_allclose(step(0),step(0,True),atol=1e-12)
        cs = step(1j*1e-20,True).imag/1e-20
        fd = (step(1e-6)-step(-1e-6))/2e-6
        self.assertLess(np.linalg.norm(fd-cs)/np.linalg.norm(cs),1e-6)

    def test_nested(self):
        from second import nested,predict_nested
        z = geometry(self.g,self.x,self.y)[-1]
        score,u,v,gates,m,m2,p = nested(z)
        np.testing.assert_allclose((u*v).sum(1),0,atol=1e-12)
        np.testing.assert_allclose(m+m2+p,z,atol=1e-12)
        for a,b in [(m,m2),(m2,p),(m,p)]:
            np.testing.assert_allclose((a*b).sum(1),0,atol=1e-12)
        z[3] *= 6
        np.testing.assert_allclose(nested(z)[2][3],v[3],atol=1e-12)
        args = [self.g,self.x,self.y,self.parts[-1][0][:32],self.parts[-1][1][:32]]
        rng = np.random.default_rng(17993)
        delta = [rng.normal(size=a.shape) for a in args]
        def step(t,analytic=False):
            return predict_nested(*(a+t*b for a,b in zip(args,delta)),analytic=analytic)
        cs = step(1j*1e-20,True).imag/1e-20
        fd = (step(1e-6)-step(-1e-6))/2e-6
        self.assertLess(np.linalg.norm(fd-cs)/np.linalg.norm(cs),1e-6)

    def test_replay_and_splits(self):
        a,b = evaluate(17992,512,'shared')
        c,d = evaluate(17992,512,'shared')
        for row in a+c:
            del row['fit_ns']
        self.assertEqual(a,c)
        for key in b:
            np.testing.assert_array_equal(b[key],d[key])
        self.assertEqual(a[0]['weak'],a[3]['weak'])
        (g,x,y,_),_,(gt,xt,_,_) = sample(17992,512,'shared')[0]
        a0,b0,*_ = geometry(g,x,y)
        np.testing.assert_allclose(gt@b0+(xt-gt@a0)@(b['recursive_scores']*b['d'][:,None]),
                                   predict(g,x,y,gt,xt),atol=1e-12)


if __name__ == '__main__':
    unittest.main()
