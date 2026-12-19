"""Run from replication/ with the parent study files as in README.md."""
import numpy as np
from blocks import tree,whiten,evidence,replicate
from fit import family
from scaling import ridge
from score_fixed import replay
from signals import generate
from replay_field import replay as parent

def algebra():
    rng=np.random.default_rng(8721)
    for size in (1,2,3,9,13,51,60):
        T,levels=tree(size,rng.permutation(size))
        assert np.linalg.matrix_rank(T)==size
        np.testing.assert_allclose(T[:,1:].sum(0),0,atol=1e-12)
        assert (np.diff(levels)>=0).all()
        X=rng.normal(size=(size+50,size))
        G=X.T@X/len(X)
        U=whiten(G,T)
        np.testing.assert_allclose(U.T@G@U,np.eye(size),atol=1e-11)
        h=rng.normal(size=size)
        beta,_=replicate(G,np.tile(h,(4,1)),T,levels)
        np.testing.assert_allclose(G@beta,h,atol=1e-11)
        beta,_=replicate(G,np.array([h,-h]),T,levels)
        np.testing.assert_allclose(beta,0,atol=1e-11)
        for k in (2,5,11):
            z=rng.normal(size=(k,size))
            cross,noise,total=evidence(z)
            pairs=np.mean([z[i]@z[j] for i in range(k) for j in range(i)])
            np.testing.assert_allclose(cross,pairs,atol=1e-12)
            np.testing.assert_allclose(cross+noise,total,atol=1e-12)
    for seed in [None,*range(8)]:
        T,groups=family(seed=seed)
        assert T.shape==(125,125) and np.linalg.matrix_rank(T)==125
        np.testing.assert_array_equal(T[:,:9],family()[0][:,:9])
    print('PASS tree, pilot metric, exact recovery, null, pairwise energies and ordered controls')

def check_ridge():
    rng=np.random.default_rng(652)
    x=rng.normal(size=(90,10))+2
    y=x[:,0]+rng.normal(size=len(x))
    A=np.column_stack([np.ones(len(x)),x])
    n=len(x)
    coef=ridge(A.T@A/n,A.T@y/n,y@y/n,n)
    Z=(x-x.mean(0))/x.std(0)
    best=np.inf
    for h in np.logspace(-6,4,41):
        H=Z@np.linalg.solve(Z.T@Z+n*h*np.eye(10),Z.T)+1/n
        loss=np.mean((H@y-y)**2)/(1-np.trace(H)/n)**2
        if loss<best:
            best=loss
            fitted=H@y
    np.testing.assert_allclose(A@coef,fitted,atol=1e-10)
    print('PASS direct smoother matrix vs GCV moment calculation')

def integration():
    x=np.load('rep_fit.npz')['x'][:500]
    s=generate(x)
    gold=parent(x)
    check=replay(s,np.load('weights.npz'))
    np.testing.assert_allclose(check['rank9'],gold['rank9_refresh'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(check['sensitivity'],gold['tangent_sensitive'],rtol=0,atol=1e-10)
    a=np.load('rep_fit_signals.npy',mmap_mode='r')
    np.testing.assert_allclose(s,a[:500],atol=1e-10,rtol=0)
    fitted=np.load('weights.npz')['soft']
    t=a[100000:,14:].sum(1)
    r=np.load('rep_fit.npz')['y'][100000:]-a[100000:,0]
    np.testing.assert_allclose(fitted[14:65],np.clip(t@r/(t@t),0,1),atol=1e-12)
    print('PASS two parent predictions, feature replay and independent tail fit')

if __name__=='__main__':
    algebra()
    check_ridge()
    integration()
