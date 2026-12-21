import unittest
from pilot import *
from explore import probe,moments,centre,old_low

class Tests(unittest.TestCase):
    def test_probe(self):
        rng=np.random.default_rng(31)
        n,m=46,8
        h,d,y=map(centre,[rng.normal(size=(n,j)) for j in (m,m,3)])
        h[:,2]=h[:,1]
        pen=np.geomspace(1e-5,1e4,m)
        power,coef,deriv,curv,score,var,b=probe(moments(h,d,y),n,2,pen)
        for i in range(m):
            mask=np.arange(m)!=i
            x=h[:,mask]
            M=np.eye(n)-x@np.linalg.solve(x.T@x+np.diag(pen[mask]),x.T)
            z=h[:,i]
            u=d[:,i]
            s=z@M@z+n*1e-9
            beta=z@M@y/s
            np.testing.assert_allclose(power[i],s,rtol=2e-7)
            np.testing.assert_allclose(coef[i],beta,atol=1e-7)
            np.testing.assert_allclose(deriv[i],u@M@(y-z[:,None]*beta),atol=1e-7)
            np.testing.assert_allclose(curv[i],u@M@u-(u@M@z)**2/s,rtol=1e-7)
    def test_score(self):
        p=Setting("test",n=150,families=4,satellites=3)
        for r,a in zip(measure(131,p,BASELINES),evaluate(131,p,BASELINES)):
            for j in set(r)&set(a)-{"case","mode","seconds"}:np.testing.assert_allclose(r[j],a[j])
    def test_split(self):
        p=Setting("test",n=180,families=4,satellites=3)
        (x,u,y),_,_,k,*_=generate(734,p)
        rng=np.random.default_rng(23)
        idx=np.r_[np.arange(k),rng.permutation(np.arange(k,x.shape[1]))]
        w,b,o=fit("split",(x,u,y),k,p.tau)
        for j in (idx,np.arange(len(idx))):
            ww,bb,oo=fit("split",(x[:,j],u[:,j],y),k,p.tau)
            for z,zz in ((w[j],ww),(b[j],bb),(o,oo)):np.testing.assert_allclose(z,zz,atol=1e-7)
        v=rng.normal(size=x.shape)
        def f(eps):
            w,b,o=fit("split",(x+v*eps,u,y),k,p.tau)
            return np.r_[w,b.ravel(),o]
        def slope(eps):return (f(eps)-f(-eps))/(2*eps)
        np.testing.assert_allclose(slope(1e-5),slope(5e-6),rtol=1e-4,atol=1e-5)
        np.testing.assert_array_equal(f(0),f(0))
