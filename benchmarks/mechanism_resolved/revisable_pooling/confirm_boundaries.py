"""Independent confirmation of a single round of motif-family corrections (MR004).
Run alongside retest.py: python confirm_boundaries.py 42004
"""
import retest as m
import numpy as np
import torch, json, sys
from pathlib import Path
from scipy.stats import norm
from sklearn.linear_model import Ridge

def holm(p, alpha=.05):
    keep=[]
    for k,i in enumerate(np.argsort(p)):
        if p[i]>alpha/(len(p)-k): break
        keep.append(int(i))
    return keep

def run(seed):
    r,pwm,p,beta,gate,pairs,gamma=m.construct(seed)
    lo=np.log2(np.maximum(pwm,1e-5)/.25)
    f=torch.tensor(lo-lo.max(1,keepdims=True),dtype=torch.float32)
    x,c=m.gen(r,9500,pwm,p,pairs)
    oracle=m.af(x,f)
    t=m.truth(oracle,c,beta,gate,pairs,gamma)
    y=t+r.normal(0,2,len(x))
    ab,c1,c2=m.pairs_test(r,pwm,p,pairs)
    cs=[c1,c1,c2,c2,c2,c2]
    tt=[m.truth(m.af(a,f),cc,beta,gate,pairs,gamma) for a,cc in zip(ab,cs)]
    td=tt[1]-tt[0]; ti=tt[5]-tt[3]-tt[4]+tt[2]
    X=m.matrix(x).tocsc(); XX=[m.matrix(a).tocsc() for a in ab]
    D=slice(0,4500); C=slice(4500,6000); V=slice(6000,7500); T=slice(7500,None)
    bank=m.grow(X[D].tocsc(),y[D],c[D],'supported')
    A=m.feats(X,bank); AA=[m.feats(a,bank) for a in XX]
    B=m.design(A,c)
    base=Ridge(alpha=5).fit(B[D],y[D])
    resid=y[D]-base.predict(B[D]); p0=base.predict(B[C])
    # Propose one member correction per multiword family on discovery data alone.
    # Parent remains available; a context-specific correction can weaken, reverse,
    # or strengthen a member. No assumption that the other members are equivalent.
    props=[]
    for j,g in enumerate(bank):
        if len(g)<2: continue
        opts=[]
        for k in g:
            if X[D,k].nnz<3: continue
            v=m.feats(X,[(k,)])[:,0]
            if np.array_equal(v[D],A[D,j]): continue
            z=np.column_stack([v*(c==0),v*(c==1)])
            scores=[]
            for h in range(2):
                q=z[D,h]; q=q-q.mean()
                scores.append((q@resid)**2/max(q@q,1.))
            opts.append((sum(scores),int(k),v))
        if not opts: continue
        _,k,v=max(opts,key=lambda a:a[0])
        Z=m.design(np.column_stack([A,v]),c)
        alt=Ridge(alpha=5).fit(Z[D],y[D])
        p1=alt.predict(Z[C]); diff=p1-p0
        # Conditional on discovery data and confirmation covariates, paired
        # loss gain has Gaussian noise SD 2*sigma*||diff||/n, sigma=2 known.
        gain=float(np.mean((y[C]-p0)**2-(y[C]-p1)**2))
        se=float(4*np.linalg.norm(diff)/len(diff))
        pval=float(norm.sf(gain/se)) if se>0 else 1.
        props.append(dict(parent=j,member=k,gain=gain,se=se,p=pval))
    accepted=holm([a['p'] for a in props])
    ids_all=sorted(set(a['member'] for a in props))
    ids_keep=sorted(set(props[i]['member'] for i in accepted))
    out=[]
    def evaluate(name,ids,scales):
        Q=m.feats(X,[(k,) for k in ids]) if ids else np.empty((len(x),0))
        P=[m.feats(z,[(k,) for k in ids]) if ids else np.empty((z.shape[0],0)) for z in XX]
        U=np.column_stack([A,Q]); UU=[np.column_stack([a,b]) for a,b in zip(AA,P)]
        best=None
        for s in scales:
            scale=np.r_[np.ones(A.shape[1]),np.full(len(ids),s)]
            Z=m.design(U*scale,c)
            for l in (1,5,20,80):
                fit=Ridge(alpha=l).fit(Z[:6000],y[:6000])
                err=np.mean((fit.predict(Z[V])-y[V])**2)
                if best is None or err<best[0]:best=(err,fit,scale,Z)
        err,fit,scale,Z=best
        q=[fit.predict(m.design(a*scale,cc)) for a,cc in zip(UU,cs)]
        d=q[1]-q[0];di=q[5]-q[3]-q[4]+q[2]
        rows=[]; inter=[]
        for j in range(m.M):
            for h in (0,1):
                ix=(np.arange(m.M*32)//32==j)&(c1==h); a,b=td[ix],d[ix]
                rows.append(dict(rank=j+1,context=h,beta=float(beta[j]),gate=int(gate[j]),n=int(ix.sum()),mse=float(np.mean((a-b)**2)),energy=float(np.mean(a*a))))
        for j in range(len(pairs)):
            for h in (0,1):
                ix=(np.arange(len(pairs)*32)//32==j)&(c2==h);a,b=ti[ix],di[ix]
                inter.append(dict(pair=pairs[j].tolist(),gamma=float(gamma[j]),context=h,n=int(ix.sum()),mse=float(np.mean((a-b)**2)),energy=float(np.mean(a*a))))
        good=[v for v in rows if v['beta'] and (v['gate']==0 or v['gate']==v['context']+1)]
        bins=[float(np.mean([1-v['mse']/max(v['energy'],1e-6) for v in good if i<v['rank']<=i+24])) for i in range(0,m.M,24)]
        out.append(dict(method=name,columns=U.shape[1],alpha=fit.alpha,validation=float(err),iid=float(np.mean((fit.predict(Z[T])-t[T])**2)),skill_bins=bins,pair_skill=float(np.mean([1-v['mse']/max(v['energy'],1e-6) for v in inter if v['gamma'] and v['context']==1])),null_mse=float(np.mean([v['mse'] for v in rows if not v['beta']])),rows=rows,interactions=inter))
    evaluate('selective',[],[1])
    evaluate('confirmed',ids_keep,[1])
    evaluate('all_proposals_shrinkage',ids_all,[.15,.35,.7,1])
    result=dict(seed=seed,bank=[[m.word(k) for k in g] for g in bank],proposals=[dict(a,word=m.word(a['member']),accepted=i in accepted) for i,a in enumerate(props)],models=out)
    Path(f'confirmation_{seed}.json').write_text(json.dumps(result,indent=2)+'\n')
    print('proposed',len(props),'accepted',len(accepted),flush=True)
    for a in out: print({k:v for k,v in a.items() if k not in ('rows','interactions')},flush=True)
    return result

if __name__=='__main__':
    for seed in map(int,sys.argv[1:]): run(seed)
