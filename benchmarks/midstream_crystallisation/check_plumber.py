"""Numerical and replay checks, including a known change of stability."""
import csv
from time import perf_counter
import numpy as np
import plumber as p
import plumber_replicate as r


def math_checks():
    rng = np.random.default_rng(93701)
    n = p.N
    for _ in range(25):
        W = (rng.random((n,n))<.5)/16
        y = rng.normal(size=(n,n))
        u,v = rng.normal(size=(2,n))
        g = W*(y-np.outer(u,v))
        def grad(x):
            a,b = np.split(x,2)
            h = W*(y-np.outer(a,b))
            return np.r_[p.L*a-h@b,p.L*b-h.T@a]
        def loss(a,b):
            return .5*((W*(y-np.outer(a,b))**2).sum()+p.L*(a@a+b@b))
        d = rng.normal(size=2*n)
        d /= np.linalg.norm(d)
        x = np.r_[u,v]
        eps = 1e-5
        finite = (grad(x+d*eps)-grad(x-d*eps))/(2*eps)
        np.testing.assert_allclose(p.hessian(W,g,u,v)@d,finite,atol=1e-8)
        a,b = p.line(W,g,u,v,d)
        assert abs(grad(np.r_[a,b])@d)<1e-7 and loss(a,b)<=loss(u,v)+1e-10
        np.testing.assert_allclose(p.gain(W,g,u,v,a,b),loss(u,v)-loss(a,b),atol=1e-10)
    # At x = 0, the Hessian eigenvalue crosses zero at target singular value L.
    W = np.ones((n,n))
    for ratio in (.5,1.,1.5,3.):
        y = np.zeros_like(W)
        y[0,0] = ratio*p.L
        U,V = np.zeros((2,n,3))
        U[1,0]=V[1,0]=U[2,1]=V[2,1]=1.
        before = U@V.T
        eig,norm,mode,gain = p.visit('plumber',W,y,U,V,rng)
        assert norm==0 and abs(eig-(1-ratio)*p.L)<1e-10
        assert (mode=='neg') == (ratio>1)
        np.testing.assert_allclose(U@V.T-before,np.eye(n,1)@np.eye(1,n)*max(0.,(ratio-1)*p.L),atol=1e-10)
        print('ratio',ratio,'eigenvalue',round(eig,6),mode,'gain',round(gain,9))


def replay():
    def compare(path,seed,rows,kind=None):
        with open('repairs/'+path+'.tsv') as f:
            ref = [r for r in csv.reader(f,delimiter='\t')
                   if r[0]==str(seed) and (kind is None or r[1]==kind)]
        assert ref and ref==[list(map(str,row)) for row in rows],path
    for k in ('signal','weak','null','dormant','perm'):
        a,b=p.run((79101,k),poison=True)
        compare(k,79101,a)
        compare(k+'_events',79101,b)
        if k in ('signal','weak','null'):
            compare('replicate',80101,r.run((80101,k),poison=True),k)
            rows=r.run((79101,k))
            for _,_,t,name,*scores in rows:
                if name in ('gd','alternate','plumber','hybrid'):
                    row=next(x for x in a if x[1]==t and x[2]==name)
                    assert list(row[4:9])==scores[:5]
    print('Masked replays and shared arms OK')


def cost():
    # Unbatched fixed update counts, including diagnostics and recomputation.
    for seed in range(81101,81109):
        y,mask,_,_,_,_,_,_,_,rng,_=p.world(seed,512,'signal')
        W = mask/16
        X,Y=rng.normal(0,.12,(2,p.N,3))
        for name in rng.permutation(['gd','alternate','plumber','hybrid']):
            a,b=np.zeros((2,p.N))
            U,V=X.copy(),Y.copy()
            start=perf_counter()
            for t in range(316):
                g=W*(y-a[:,None]-b-U@V.T)
                if t in p.VISITS and name!='gd':
                    p.visit(name,W,g,U,V,rng)
                    g=W*(y-a[:,None]-b-U@V.T)
                a+=p.LR*(g.sum(1)-p.L*a)
                b+=p.LR*(g.sum(0)-p.L*b)
                du=g@V-p.L*U
                V+=p.LR*(g.T@U-p.L*V)
                U+=p.LR*du
            print('ms',seed,name,round(1000*(perf_counter()-start),3))


if __name__=='__main__':
    math_checks()
    replay()
    cost()
