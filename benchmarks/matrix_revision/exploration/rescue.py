"""Fresh paired seed clusters for initially low-support candidates."""
from sensitivity import *
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace


def trial(job):
    p,seed=job
    train,_,(x,u,y,mu),k,_,live,xp,up,target=generate(seed,p)
    n,m=train[0].shape
    f=p.families
    rng=np.random.default_rng([seed,851])
    theta=np.r_[np.zeros(k),rng.uniform(-.45,.45,m-k)]
    def rot(x,u,t):
        return x*np.cos(t)-u*np.sin(t),x*np.sin(t)+u*np.cos(t)
    x,u=rot(x,u,theta)
    xp,up=rot(xp,up,theta[f:])
    xx,uu=rot(*train[:2],theta)
    feed=xx,uu,train[2]
    # Explicit replay of the screening probability before exposing truth.
    w=np.zeros(k)
    for _ in range(6):
        w=revise_anchor(xx[:,:k],uu[:,:k],fm.centre(feed[2]),w,p.tau,product_inverse)
    h,d=map(fm.centre,activate(xx[:,:k],uu[:,:k],w,p.tau))
    a=fm.centre(activate(xx[:,k:],uu[:,k:],0,p.tau)[0])
    _,prob=attend_bank(np.column_stack((h,d)),fm.centre(feed[2]),a[:,:,None],np.zeros(1))
    rows=[]
    for name in ("screen","tangent","damped"):
        w,b,o=joint(feed,k,p.tau,name)
        h=activate(x,u,w,p.tau)[0]
        delta=activate(xp[:,k-f:],up[:,k-f:],w[k:],p.tau)[0]-h[:,k:]
        response=delta[:,:,None]*b[None,k:,:]
        truth=target[:,k-f:,:]
        true=live[k-f:]
        power=np.mean(truth**2,axis=(0,2))
        err=np.mean((response[:,true]-truth)**2,axis=(0,2))
        decoy=np.mean(response[:,~true]**2,axis=(0,2))
        low=prob[true]<.10
        row=dict(n=n,seed=seed,mode=name,eligible=int(low.sum()),rescued=int(np.sum(low&(err<.5*power))),
                 half=int(np.sum(err<.5*power)),false=int(np.sum(decoy>.5*power.mean())),
                 null_mse=decoy.mean(),excess=np.mean((h@b+o-mu)**2),
                 hidden=1-err.sum()/power.sum(),net=1-(err.sum()+decoy.sum())/power.sum())
        for j in range(len(err)):
            row.update({f"prior_{j}":prob[true][j],f"error_ratio_{j}":err[j]/power[j]})
        if not all(np.isfinite(v) for k0,v in row.items() if k0!="mode"):raise FloatingPointError(row)
        rows.append(row)
    return rows


def main():
    out=Path("rescue")
    out.mkdir(exist_ok=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,block in enumerate(pool.map(trial,[(p,s) for p in (edge,hard) for s in range(8101,8125)]),1):
            rows.extend(block)
            if i%6==0:
                print(i,"of 48",flush=True)
                (out/"raw.tsv").write_text(tsv(rows))
    rng=np.random.default_rng(8201)
    sample=rng.integers(24,size=(10000,24))
    summary=[]
    for n in (1024,256):
        def val(mode,j):
            return np.array([r[j] for r in rows if r["mode"]==mode and r["n"]==n])
        count=val("screen","eligible")
        den=count[sample].sum(1)
        for name in ("screen","tangent","damped"):
            assert np.array_equal(count,val(name,"eligible"))
            diff=val(name,"rescued")-val("screen","rescued")
            use=den>0
            draws=diff[sample].sum(1)[use]/den[use]
            lo,hi=np.quantile(draws,[.025,.975])
            summary.append(dict(n=n,mode=name,seeds=24,contributing=int(np.sum(count>0)),
                     eligible=count.sum(),rescued=val(name,"rescued").sum(),
                     gain=diff.sum()/count.sum(),lo=lo,hi=hi,valid_bootstrap=int(use.sum()),
                     false=val(name,"false").sum(),**{j:val(name,j).mean()
                         for j in ("half","hidden","net","null_mse","excess")}))
    (out/"summary.tsv").write_text(tsv(summary))
    print(tsv(summary))

if __name__=="__main__":main()
