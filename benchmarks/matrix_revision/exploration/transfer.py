"""Group-disjoint out-of-fold evaluation on the existing yeast demonstration."""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
from yeast_data import load,groups,words,SHA
from joint import attend_bank,joint_head,direct
from report import tsv

SEED=7421
RIDGE=(.0001,.001,.01,.1,1.)
MODES=("background","point","mixture","ridge_total","ridge_bins")


def counts(x,k):
    n=len(x)
    w=words(x,k)
    code=w+4**k*np.arange(n)[:,None]
    def hist(ids):
        return np.bincount(ids.ravel(),minlength=n*4**k).reshape(n,-1).astype(float)
    if k==3:
        return np.stack([hist(a) for a in np.split(code,3,axis=1)],axis=2)
    return hist(code)


def design(x):
    h=np.column_stack((counts(x,1),counts(x,2)))
    bins=counts(x,3)
    f=np.concatenate((bins.sum(axis=2,keepdims=True),bins),axis=2)
    return h,f


def standard(x,train):
    return (x-x[train].mean(0))/(x[train].std(0)+1e-8)


def ridge(x,y,tr,penalty):
    z=standard(x,tr)
    a=z[tr]
    ym=y[tr].mean(0)
    b=np.linalg.solve(a.T@a+len(a)*penalty*np.eye(a.shape[1]),a.T@(y[tr]-ym))
    return z@b+ym


def predict(h,f,y,tr,inner,mode):
    if mode.startswith("ridge"):
        v=f[:,:,0] if mode=="ridge_total" else f[:,:,1:].reshape(len(f),-1)
        z=np.column_stack((h,v))
        learn,check=tr[~inner],tr[inner]
        loss=[np.mean((ridge(z,y,learn,r)[check]-y[check])**2) for r in RIDGE]
        if not np.isfinite(loss).all():raise FloatingPointError(loss)
        selected=RIDGE[np.argmin(loss)]
        return ridge(z,y,tr,selected),selected
    # A small common ridge handles exact compositional dependencies.
    x=standard(h,tr)
    a=x[tr]
    ym=y[tr].mean(0)
    yc=y[tr]-ym
    reg=len(a)*1e-9*np.eye(a.shape[1])
    if mode=="background":
        partial=np.zeros_like(y)
    else:
        v=f[:,:,:1] if mode=="point" else f
        v=v-v[tr].mean(0)
        weights,prob=attend_bank(a,yc,v[tr],np.zeros(v.shape[2]),direct)
        u=np.einsum("nqt,qt->nq",v,weights)
        partial=u@joint_head(a,yc,u[tr],prob,direct)
    b=np.linalg.solve(a.T@a+reg,a.T@(yc-partial[tr]))
    return ym+partial+x@b,None


def permute(y,g,tr,rng):
    out=y.copy()
    train_groups=g[tr]
    labels,sizes=np.unique(train_groups,return_counts=True)
    order=tr[np.argsort(train_groups,kind="stable")]
    for size in np.unique(sizes):
        loc=order[np.repeat(sizes==size,sizes)].reshape(-1,size)
        out[loc]=y[rng.permutation(loc)]
    return out


def main(path,out):
    x,y,idx=load(path)
    g=groups(x)
    h,f=design(x)
    rng=np.random.default_rng(SEED)
    fold=rng.permutation(g.max()+1)[g]%5
    inner=rng.permutation(g.max()+1)[g]%5==0
    oof=np.zeros((len(x),len(MODES)*2))
    traces=[]
    for i in range(5):
        te=np.flatnonzero(fold==i)
        tr=np.flatnonzero(fold!=i)
        assert not np.intersect1d(g[tr],g[te]).size
        assert not np.intersect1d(g[tr[inner[tr]]],g[tr[~inner[tr]]]).size
        for control,yy in enumerate((y,permute(y,g,tr,rng))):
            # No held-out outcomes available in fitting, even for baselines.
            source=yy.copy()
            source[te]=np.nan
            for j,mode in enumerate(MODES):
                start=time.perf_counter()
                pred,pen=predict(h,f,source,tr,inner[tr],mode)
                secs=time.perf_counter()-start
                if not np.isfinite(pred).all():raise FloatingPointError((i,mode))
                oof[te,control*len(MODES)+j]=pred[te,0]
                traces.append(dict(fold=i,n=len(te),permuted=control,mode=mode,
                                   mse=np.mean((pred[te]-y[te])**2),ridge=pen,seconds=secs))
        print("fold",i+1,"of 5",flush=True)
    summary=[]
    names=[]
    for j,pred in enumerate(oof.T):
        mode=MODES[j%len(MODES)]
        perm=j//len(MODES)
        err=np.mean((pred-y[:,0])**2)
        summary.append(dict(mode=mode,permuted=perm,mse=err,r2=1-err/y.var(),
                            r=np.corrcoef(pred,y[:,0])[0,1]))
        names.append(("perm_" if perm else "")+mode)
    out.mkdir(exist_ok=True)
    np.savetxt(out/"oof.tsv.gz",np.column_stack((idx,g,fold,oof)),delimiter="\t",
               fmt=["%d"]*3+["%.12g"]*len(names),
               header="\t".join(["row_zero_based","group","fold"]+names),comments="")
    (out/"scores.tsv").write_text(tsv(summary))
    (out/"folds.tsv").write_text(tsv(traces))
    files=["transfer.py","yeast_data.py","joint.py","attention.py","explore.py"]
    (out/"manifest.json").write_text(json.dumps(dict(seed=SEED,sha256=SHA,
            python=platform.python_version(),numpy=np.__version__,
            sources={s:hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest() for s in files}),indent=2))
    print(tsv(summary))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("data",type=Path)
    cli.add_argument("--out",type=Path,default=Path("yeast"))
    args=cli.parse_args()
    main(args.data,args.out)
