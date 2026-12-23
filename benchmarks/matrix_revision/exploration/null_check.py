"""Block permutation test, batched through the same one-output mixture equations."""
import sys
from transfer import *
from explore import EPS,GPRIOR


def batch(h,f,yy,tr,te):
    # yy is n by permutations. These columns are separate single-output fits.
    v=standard(h,tr)
    a=v[tr]
    n,k=a.shape
    q,t=f.shape[1:]
    mean=yy[tr].mean(0)
    yc=yy[tr]-mean
    g=f.reshape(len(f),-1)
    g=g-g[tr].mean(0)
    c=direct(a.T@a+n*EPS*np.eye(k))
    z=yc-a@(c@(a.T@yc))
    u=g[tr]-a@(c@(a.T@g[tr]))
    penalty=n*EPS
    gu=u.T@u
    gg=g[tr].T@g[tr]
    d=gu.diagonal()+penalty
    prior=(gg.diagonal()+penalty)/GPRIOR
    var=np.sum(z*z,axis=0)/(n-1-k)+1e-10
    cross=z.T@u
    logits=.5*(cross**2/var[:,None]/(d+prior)-np.log1p(d/prior))
    logits=logits.reshape(-1,q,t)-np.log(t)
    marginal=np.logaddexp.reduce(logits,axis=2)
    weights=np.exp(logits-marginal[:,:,None])
    prob=.5+.5*np.tanh(.5*(marginal-np.log(q)))
    def aggregate(mat):
        return np.einsum("bqt,qtru,bru->bqr",weights,mat.reshape(q,t,q,t),weights,optimize=True)
    gram=aggregate(gu)
    d2=gram.diagonal(axis1=1,axis2=2)+penalty
    prior2=(aggregate(gg).diagonal(axis1=1,axis2=2)+penalty)/GPRIOR
    pen=(prior2+(1-prob)*d2)/(prob+1e-8)
    j=np.arange(q)
    gram[:,j,j]+=pen
    rhs=(weights*cross.reshape(-1,q,t)).sum(2)
    b=np.linalg.solve(gram,rhs[:,:,None])
    full=(weights*b).reshape(len(weights),-1).T
    return mean+g[te]@full+v[te]@(c@(a.T@(yc-g[tr]@full)))


def test(path,out):
    x,y,idx=load(path)
    h,f=design(x)
    g=groups(x)
    fold=np.random.default_rng(SEED).permutation(g.max()+1)[g]%5
    rng=np.random.default_rng(7511)
    draws=np.tile(y,(1,100))
    # Shuffle whole components of equal size WITHIN each outer fold so that
    # every label stays on its original side of every train/test boundary.
    for i in range(5):
        at=np.flatnonzero(fold==i)
        for j in range(1,100):draws[at,j]=permute(y,g,at,rng)[at,0]
    pred=np.zeros_like(draws)
    for i in range(5):
        tr=np.flatnonzero(fold!=i)
        te=np.flatnonzero(fold==i)
        pred[te]=batch(h,f,draws,tr,te)
        for j in (0,1):
            ref,_=predict(h,f,draws[:,j:j+1],tr,None,"mixture")
            np.testing.assert_allclose(pred[te,j],ref[te,0],atol=1e-7,rtol=1e-7)
        print("validated fold",i+1,flush=True)
    mse=np.mean((pred-draws)**2,axis=0)
    r2=1-mse/y.var()
    if not np.all(np.isfinite(r2)):raise FloatingPointError(r2)
    (out/"permutation.tsv").write_text(tsv([dict(index=i,mse=mse[i],r2=r2[i]) for i in range(len(r2))]))
    print("observed, permuted mean, permuted min/max, one-sided p",r2[0],r2[1:].mean(),
          r2[1:].min(),r2[1:].max(),np.sum(r2>=r2[0])/len(r2))

if __name__=="__main__":
    test(Path(sys.argv[1]),Path(sys.argv[2]))
