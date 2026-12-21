"""Independent NumPy replay of the archived Torch fit, including analytic angle gradients.

This is an audit, not a replacement for run.py. Check the maximum absolute
discrepancy of the scientific metrics on a few original jobs, excluding time.
"""
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve

HERE = Path(__file__).resolve().parent


def trial(seed, p, n, ratio, perm):
    rng = np.random.default_rng(np.random.SeedSequence([seed, p, n, ratio, perm]))
    k, m = p//4, 3*n+1024
    z = .8*rng.normal(size=(m,k,4))+.6*rng.normal(size=(m,k,1))
    r = rng.normal(size=(m,1))
    u = rng.normal(size=(3,4))
    u /= np.linalg.norm(u,axis=1,keepdims=True)
    ids = rng.choice(k,3,replace=False)
    signs = np.array([1.,-1.,1.])
    signal = np.tanh(np.einsum("nkd,kd->nk",z[:,ids],u))
    clean = r[:,0]*ratio*.3+.3*np.sum(signal*signs,axis=1)
    assert np.max(np.abs(clean-r[:,0]*ratio*.3)) <= .9+1e-12
    y=clean+rng.normal(0,.3,m)
    if perm:y[:3*n]=y[:3*n][rng.permutation(3*n)]
    a,b,c,e = slice(0,n),slice(n,2*n),slice(2*n,3*n),slice(3*n,None)

    def residual(r,y):
        return y-r[:,0]*(r[:,0]@y)/(r[:,0]@r[:,0])

    ya = residual(r[a],y[a])
    v = np.einsum("nkd,n->kd",z[a],ya)
    v /=np.linalg.norm(v,axis=1,keepdims=True)+1e-12
    for _ in range(8):
        h=np.tanh(np.einsum("nkd,kd->nk",z[a],v))
        h0=h-r[a]@(r[a].T@h)/(r[a].T@r[a])
        g=np.einsum("nkd,nk->kd",z[a],(1-h*h)*ya[:,None]) * (2*(h0.T@ya)/n**2)[:,None]
        v=v+.5*g
        v/=np.linalg.norm(v,axis=1,keepdims=True)+1e-12
    h=np.tanh(np.einsum("nkd,kd->nk",z,v))
    raw=z.reshape(m,p)
    alt=.8*rng.normal(size=(1024,k,4))+.6*rng.normal(size=(1024,k,1))
    truth=np.zeros((1024,k))
    truth[:,ids]=.3*(signal[e]-np.tanh(np.einsum("nkd,kd->nk",alt[:,ids],u)))*signs
    power=np.mean(truth**2,axis=0)
    live=power>0
    def gate(H,sl):
        rr,q=r[sl],H[sl]
        q=q-rr@(rr.T@q)/(rr.T@rr)
        yy=residual(rr,y[sl])
        norm=np.maximum(np.linalg.norm(q,axis=0),1e-12)
        s=q.T@yy/norm
        noise=max(np.sqrt(np.mean(yy**2)),.3)
        return 1/(1+np.exp(-(s**2/noise**2-2*np.log(H.shape[1]))/2))

    for method,H,g,tr in [
        ("raw_ridge",raw,np.ones(p),slice(0,3*n)),
        ("learned_ridge",h,np.ones(k),slice(0,3*n)),
        ("same_evidence",h,gate(h,a),slice(0,3*n)),
        ("independent_evidence",h,gate(h,b),slice(0,3*n)),
        ("independent_strict",h,gate(h,b),c)]:
        X=H*g
        rr=r[tr]
        q=X[tr]-rr@(rr.T@X[tr])/(rr.T@rr)
        yy=residual(rr,y[tr])
        if q.shape[1]>len(q):
            w=q.T@solve(q@q.T+np.eye(len(q)),yy,assume_a="pos")
        else:
            w=solve(q.T@q+np.eye(q.shape[1]),q.T@yy,assume_a="pos")
        anchor=(rr[:,0]@(y[tr]-X[tr]@w))/(rr[:,0]@rr[:,0])
        pred=X[e]@w+r[e,0]*anchor
        w=w*g
        if H.shape[1]==p:response=np.sum((z[e]-alt)*w.reshape(k,4),axis=2)
        else:response=(h[e]-np.tanh(np.einsum("nkd,kd->nk",alt,v)))*w
        err=np.mean((response-truth)**2,axis=0)
        yield dict(method=method,mse=np.mean((pred-clean[e])**2),
                   net=1-err.sum()/power.sum(),recovered=int((err[live]<.5*power[live]).sum()),
                   decoy=err[~live].mean())


if __name__=="__main__":
    with zipfile.ZipFile(HERE/"matrix_large.zip") as a:
        raw=pd.read_csv(a.open("raw.tsv"),sep="\t")
    keys=["seed","p","n","ratio","perm"]
    reference=raw.set_index(keys+["method"])
    rows=[]
    for case in [(15001,32,128,120,0),(15001,32,128,120,1),
                 (15001,2048,512,1000,0),(15001,2048,512,1000,1),
                 (15012,2048,1024,400,0),(15012,2048,1024,400,1)]:
        for row in trial(*case):
            ref=reference.loc[(*case,row["method"])]
            item=dict(zip(keys,case))
            item["method"]=row["method"]
            for field in ("mse","net","recovered","decoy"):
                value=row[field]; archived=ref[field]
                item[field+"_difference"]=value-archived
                np.testing.assert_allclose(value,archived,rtol=1e-7,atol=1e-8)
            rows.append(item)
        print("Replayed",case,flush=True)
    pd.DataFrame(rows).to_csv(HERE/"replay.tsv",sep="\t",index=False)
    print("30 fits agree with the independently implemented replay.")
