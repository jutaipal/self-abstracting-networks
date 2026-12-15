"""Transfer to unseen tasks: protect candidate residual directions using probe validation.
All subspaces learned from past/probe tasks only; target support is used for ridge fitting.
"""
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.datasets import load_digits
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from pathlib import Path

def orth(a):
    u,s,_=np.linalg.svd(a,full_matrices=False)
    return u[:,s>1e-8]

def coef(x,y):
    return np.linalg.lstsq(x-x.mean(0),y-y.mean(0),rcond=1e-8)[0]

def rrr(x,y,k):
    b=coef(x,y); fit=(x-x.mean(0))@b
    _,_,v=np.linalg.svd(fit,full_matrices=False)
    return orth(b@v[:k].T)

def ridge(x,y,z,return_cv=False):
    # exact leave-one-out CV over a fixed ridge grid, intercept unpenalised
    mx=x.mean(0); my=y.mean(0); a=x-mx; b=y-my
    u,s,v=np.linalg.svd(a,full_matrices=False); best=None
    for lam in (.01,.1,1,10,100):
        d=s*s/(s*s+lam); fitted=u@(d[:,None]*(u.T@b)); h=1/len(x)+(u*u)@d
        score=np.mean(((b-fitted)/np.maximum(1-h[:,None],1e-8))**2)
        if best is None or score<best[0]:best=(score,v.T@((s/(s*s+lam))[:,None]*(u.T@b)))
    pred=my+(z-mx)@best[1]
    return (pred,best[0]) if return_cv else pred

def protected(x,y,p,k):
    # Past base plus at most two probe-specific directions, confirmed independently.
    a,b=np.array_split(np.arange(len(x)),2)
    y=(y-y[a].mean(0))/np.maximum(y[a].std(0),1e-8)
    p=(p-p[a].mean(0))/np.maximum(p[a].std(0),1e-8)
    base=rrr(x[a],y[a],k-2)
    c=coef(x[a],p[a]); c-=base@(base.T@c); u=orth(c)[:,:2]
    pred=ridge(x[a]@base,p[a],x[b]@base); ps=[]
    for j in range(u.shape[1]):
        v=np.column_stack([base,u[:,j]]); new=ridge(x[a]@v,p[a],x[b]@v)
        d=np.mean((p[b]-pred)**2-(p[b]-new)**2,axis=1)
        sd=d.std(ddof=1)/np.sqrt(len(d)); ps.append(t.sf(d.mean()/max(sd,1e-12),len(d)-1))
    keep=[]
    for i,j in enumerate(np.argsort(ps)):
        if ps[j]>.05/(len(ps)-i):break
        keep.append(j)
    return np.column_stack([base,u[:,keep]]),len(keep)

def trial(x,y,p,xt,yt,xs,ys,rng,k,case,seed):
    # Standardize inputs on representation-training observations, not target/test.
    m=x.mean(0); s=x.std(0);s[s<1e-8]=1
    x,xt,xs=[(a-m)/s for a in (x,xt,xs)]
    # Equal task weighting across outputs for pooled methods.
    def std(a):return (a-a.mean(0))/np.maximum(a.std(0),1e-8)
    y,p=std(y),std(p)
    q,kept=protected(x,y,p,k)
    a=np.arange(len(x)//2); yhalf,p_half=std(y[a]),std(p[a])
    models={'past_RRR':rrr(x,y,k),'pooled_RRR':rrr(x,np.column_stack([y,p]),k),
            'past_RRR_half':rrr(x[a],yhalf,k),'past_RRR_half3':rrr(x[a],yhalf,k-2),
            'pooled_RRR_half':rrr(x[a],np.column_stack([yhalf,p_half]),k),
            'probe_RRR':rrr(x,p,k),'PCA':np.linalg.svd(x-x.mean(0),full_matrices=False)[2][:k].T,
            'PLS_pooled':orth(PLSRegression(n_components=k,scale=False).fit(x,np.column_stack([y,p])).x_weights_),
            'random':orth(rng.normal(size=(x.shape[1],k))),'protected':q,'full_ridge':np.eye(x.shape[1])}
    cv={}
    for name,v in models.items():
        pred,err=ridge(xs@v,ys,xt@v,True)
        cv[name]=(err,pred,v.shape[1])
        score=roc_auc_score(yt,pred,average='macro') if case=='digits' else 1-np.sum((yt-pred)**2)/np.sum((yt-yt.mean(0))**2)
        yield (case,seed,name,v.shape[1],score,kept if name=='protected' else -1)
    for name,choices in [('adaptive_protected',['protected','full_ridge']),('adaptive_existing',['past_RRR','pooled_RRR','probe_RRR','PCA','PLS_pooled','full_ridge'])]:
        _,pred,rank=min((cv[c] for c in choices),key=lambda a:a[0])
        score=roc_auc_score(yt,pred,average='macro') if case=='digits' else 1-np.sum((yt-pred)**2)/np.sum((yt-yt.mean(0))**2)
        yield (case,seed,name,rank,score,-1)

def main():
    rows=[]; digits=load_digits(); X=digits.data; labels=digits.target; one=np.eye(10)[labels]
    for seed in range(40):
        rng=np.random.default_rng(2027+seed); n=1400; d=40; k=5
        u=orth(rng.normal(size=(d,10))); x=rng.normal(size=(n,d)); y=x@u[:,:3]@rng.normal(size=(3,8))+rng.normal(size=(n,8))
        for case,probe,target in [('stable',(0,1,2),(0,1,2)),('probe_shift',(3,4),(3,4)),('unrelated',(3,4),(5,6)),('noise_probe',(),(0,1,2))]:
            p=x@u[:,probe]@rng.normal(size=(len(probe),4))+rng.normal(size=(n,4))
            z=x@u[:,target]@rng.normal(size=(len(target),4))+rng.normal(size=(n,4))
            rows.extend(trial(x[:300],y[:300],p[:300],x[400:],z[400:],x[300:340],z[300:340],rng,k,case,seed))
        ix=rng.permutation(len(X)); a,b,c=ix[:900],ix[900:980],ix[980:]
        rows.extend(trial(X[a],one[a,:5],one[a,5:7],X[c],one[c,7:],X[b],one[b,7:],rng,5,'digits',seed))
    df=pd.DataFrame(rows,columns=['case','seed','method','rank','score','confirmed']); out=Path(__file__).parent
    df.to_csv(out/'adaptation_subspace_runs.tsv',sep='\t',index=False)
    s=df.groupby(['case','method'])[['rank','score','confirmed']].mean();s.to_csv(out/'adaptation_subspace_summary.tsv',sep='\t');print(s.round(4).to_string())
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
