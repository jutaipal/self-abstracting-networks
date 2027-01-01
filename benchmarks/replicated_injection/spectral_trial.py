"""Exploratory permutation audit and exact second-moment check."""
import csv
from pathlib import Path
import numpy as np
from spectral import build_normalized_laplacian_sparse,lanczos_fiedler_mode
from spectral_orbit import features,cluster,squared_prediction


def shapes():
    for n in (16,64,128):
        i=np.eye(n)
        c=np.roll(i,1,axis=0)+np.roll(i,-1,axis=0)
        yield "cycle",c.copy(),2
        yield "pendants",np.block([[c,i],[i,np.zeros_like(c)]]),2
        c[0,-1]=c[-1,0]=0
        yield "path",c,1
    yield "triangle",np.ones((3,3))-np.eye(3),2
    a=np.ones((5,17))
    yield "bipartite",np.block([[np.zeros((5,5)),a],[a.T,np.zeros((17,17))]]),20


def reference(a,seed):
    lap,_,deg=build_normalized_laplacian_sparse(a)
    lam,u,res=lanczos_fiedler_mode(lap,deg,seed=seed)
    return lam,len(a)*u*u,res


def check(name,a,rank):
    n=len(a)
    lam,u=cluster(a)
    assert u.shape==(n,rank)
    e,grad=features(u,a)
    if name=="cycle":
        np.testing.assert_allclose(lam,1-np.cos(2*np.pi/n),atol=1.e-12)
        np.testing.assert_allclose(e,1,atol=1.e-10)
    if name=="triangle":
        np.testing.assert_allclose(lam,1.5)
    g=np.random.default_rng([n,70101])
    r=np.linalg.qr(g.normal(size=(rank,rank)))[0]
    np.testing.assert_allclose(features(u@r,a),(e,grad),atol=1.e-10)
    h=g.normal(size=n)
    amp=.4
    cases=np.concatenate([u,-u],axis=1)
    y=(h[:,None]+amp*np.sqrt(n)*cases)**2
    pred=squared_prediction(h,amp,u)
    np.testing.assert_allclose(pred,y.mean(1),rtol=1e-12,atol=1e-12)
    for seed in range(70101,70133):
        p=np.random.default_rng(seed).permutation(n)
        ap=a[p][:,p]
        lp,up=cluster(ap)
        assert up.shape==u.shape
        ep,gp=features(up,ap)
        err=np.max(np.abs(ep-e[p]))
        ge=np.max(np.abs(gp-grad[p]))
        assert max(err,ge,abs(lp-lam))<1.e-9
        lh,f,res=reference(a,seed)
        _,fp,rp=reference(ap,seed)
        single=h*h+amp**2*f
        mse=lambda guess: float(np.mean((y-guess[:,None])**2))
        observed=mse(single)-mse(pred)
        np.testing.assert_allclose(observed,np.mean((single-pred)**2),atol=1.e-12)
        # Deliberate falsifier: the hidden axis is actually the learner's first mode.
        yield dict(graph=name,n=n,seed=seed,rank=rank,true_dense_lambda=lam,
                   upstream_lambda=lh,residual=max(res,rp),
                   single_perm=np.max(np.abs(f[p]-fp)),projector_perm=err,gradient_perm=ge,
                   energy_range=np.ptp(e),mean_mse=mse(pred),single_mse=mse(single),
                   excess=observed,aligned_loss=np.mean((single-pred)**2))


if __name__=="__main__":
    for bad in (np.eye(3),np.kron(np.eye(2),np.ones((3,3))-np.eye(3))):
        try:
            cluster(bad)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    rows=[r for args in shapes() for r in check(*args)]
    with Path("results/spectral.tsv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows),"permutation checks")
