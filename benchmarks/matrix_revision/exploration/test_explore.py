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
    def test_shift(self):
        from shift import shifted
        train,val,(x,u,y,mu),k,(ids,ang),live,xp,up,t=shifted(6100,WIDE)
        original=generate(6100,WIDE)
        z=original[2]
        for aa,bb in ((train[2],original[0][2]),(val[2],original[1][2]),(y,z[2]),(mu,z[3])):
            np.testing.assert_array_equal(aa,bb)
        def h(x,u,w):return activate(x,u,w,WIDE.tau)[0]
        np.testing.assert_allclose(h(x[:,ids],u[:,ids],ang),h(z[0][:,ids],z[1][:,ids],original[4][1]),atol=1e-12)
        f=WIDE.families
        np.testing.assert_allclose(h(xp[:,live],up[:,live],ang[f:]),h(original[6][:,live],original[7][:,live],original[4][1][f:]),atol=1e-12)
    def test_products(self):
        from unittest.mock import patch
        from attention import product_inverse
        rng=np.random.default_rng(88)
        z=rng.normal(size=(24,9))
        a=z.T@z
        np.testing.assert_allclose(product_inverse(a)@a,np.eye(9),atol=1e-10)
        train,_,_,k,*_=generate(6099,edge)
        dense=attention(train,k,edge.tau,"dense")
        with patch("numpy.linalg.solve",side_effect=AssertionError):
            alt=attention(train,k,edge.tau,"attend")
        for u,v in zip(alt,dense):np.testing.assert_allclose(u,v,atol=1e-8)
    def test_integrate(self):
        from joint import attend_bank,product_inverse
        rng=np.random.default_rng(531)
        x,y,f=map(fm.centre,[rng.normal(size=(85,j)) for j in (6,3,15)])
        f=f.reshape(85,5,3)
        nodes=np.linspace(-.3,.3,3)
        for name in ("joint","feedback"):
            w,p=attend_bank(x,y,f,nodes,mode=name)
            ww,pp=attend_bank(x,y,np.repeat(f,2,axis=2),np.repeat(nodes,2),mode=name)
            np.testing.assert_allclose(w,ww[:,::2]*2,atol=1e-10)
            np.testing.assert_allclose(p,pp,atol=1e-10)
        train,_,_,k,*_=shifted(6070,WIDE)
        ref=joint(train,k,WIDE.tau,"joint_dense")
        for u,v in zip(joint(train,k,WIDE.tau,"joint"),ref):
            np.testing.assert_allclose(u,v,atol=1e-7)
    def test_tangent_product(self):
        from unittest.mock import patch
        train,_,_,k,*_=generate(6080,edge)
        ref=joint(train,k,edge.tau,"exact")
        with patch("numpy.linalg.solve",side_effect=AssertionError):
            result=joint(train,k,edge.tau,"tangent")
        for u,v in zip(result,ref):
            np.testing.assert_allclose(u,v,atol=1e-7)
    def test_replay_and_isolation(self):
        train,val,(x,u,y,mu),k,*_=shifted(6097,WIDE)
        x0,u0,y0=train
        assert not np.shares_memory(x,x0)
        rng=np.random.default_rng(660)
        order=np.r_[np.arange(k),rng.permutation(np.arange(k,x0.shape[1]))]
        for name in ("tangent","screen"):
            w,b,o=joint(train,k,WIDE.tau,name)
            ww,bb,oo=joint((x0[:,order],u0[:,order],y0),k,WIDE.tau,name)
            for l,r in ((w[order],ww),(b[order],bb),(o,oo)):np.testing.assert_allclose(l,r,atol=1e-8)
            for z,zz in zip((w,b,o),joint(train,k,WIDE.tau,name)):np.testing.assert_array_equal(z,zz)
