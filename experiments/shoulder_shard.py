"""Local multiplicative shoulder contrasts on the binary feature graph."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, binom
from rare_local_modes import D,N,IDX,MASK,NEI,POP,smooth,local,score,pursuit

GROUPS=[]
for h in range(2,D+1):
    x=IDX[POP==h]
    bits=np.broadcast_to(MASK,(len(x),D))[(x[:,None]&MASK)!=0].reshape(len(x),h)
    i,j=np.triu_indices(h,1)
    GROUPS.append((x,x[:,None]^bits,x[:,None]^bits[:,i]^bits[:,j],i,j))

def contrast(s,b,anchor,weight=0.,den_z=5,only=None):
    """E0 - sum_i<j Ei Ej / sum_i<j Eij; exact null identity for a product landscape.
    Counts in different bins independent; propagate gradient through all shared parents.
    Return z, predicted common excess, residual. Undefined where upstream support poor.
    """
    e=(s-b).astype(float); v=(s+b).astype(float)
    z=np.full(N,-np.inf); pred=np.full(N,np.nan); delta=np.full(N,np.nan)
    # Pool the same outward directions for the centre and each upstream bin.
    # The pooled groups have disjoint fixed-bit states, so their variances add.
    if weight:
        outward=((IDX[:,None]^anchor)&MASK)==0
        oe=np.sum(np.where(outward,e[NEI],0.),axis=1)
        ov=np.sum(np.where(outward,v[NEI],0.),axis=1)
    for x,p,g,i,j in GROUPS:
        if only is not None:
            mask=x==(only^anchor)
            if not np.any(mask): continue
            x,p,g=x[mask],p[mask],g[mask]
        x,p,g=x^anchor,p^anchor,g^anchor
        if weight:
            y=e[x]+weight*oe[x]; vy=v[x]+weight**2*ov[x]
            a=e[p]+weight*(oe[p]-e[x,None]); va=v[p]+weight**2*(ov[p]-v[x,None])
            gg=e[g]+weight*(oe[g]-e[p[:,i]]-e[p[:,j]])
            vg=v[g]+weight**2*(ov[g]-v[p[:,i]]-v[p[:,j]])
        else:
            y,vy=e[x],v[x]; a,va=e[p],v[p]; gg,vg=e[g],v[g]
        t=a.sum(1); num=(t*t-(a*a).sum(1))/2
        den=gg.sum(1); vd=vg.sum(1)
        ok=(den>den_z*np.sqrt(np.maximum(vd,1)))&(t>4*np.sqrt(np.maximum(va.sum(1),1)))&(num>0)
        f=np.divide(num,den,out=np.zeros_like(num),where=ok)
        grad=np.divide(t[:,None]-a,den[:,None],out=np.zeros_like(a),where=ok[:,None])
        gd=np.divide(f,den,out=np.zeros_like(f),where=ok)
        var=vy+(grad*grad*va).sum(1)+gd*gd*vd
        z[x[ok]]=(y-f)[ok]/np.sqrt(np.maximum(var[ok],1))
        pred[x[ok]]=f[ok]; delta[x[ok]]=(y-f)[ok]
    return z,pred,delta

def screen(s,b,weights=(0.,1.),anchor=None,z=None):
    if anchor is None: anchor=int(np.argmax(smooth(s-b)))
    if z is None: z=np.stack([contrast(s,b,anchor,w)[0] for w in weights])
    best=z.max(0)
    e=smooth(s-b); good=np.all((e[:,None]>e[NEI])|((e[:,None]==e[NEI])&(IDX[:,None]<NEI)),axis=1)
    combined=np.where(np.isfinite(best),best,np.where(good,score(s,b),-np.inf))
    combined[anchor]=-np.inf
    j=int(np.argmax(combined))
    return anchor,j,weights[int(np.argmax(z[:,j]))] if np.isfinite(best[j]) else None

def confirm_peak(s,b,j):
    # Intersection-union: all immediate raw excess contrasts and pooled enrichment.
    a=s[j]+b[NEI[j]]; v=s[NEI[j]]+b[j]
    p=binom.sf(a-1,a+v,.5).max()
    a=s[j]+s[NEI[j]].sum();v=b[j]+b[NEI[j]].sum()
    return max(p,binom.sf(a-1,a+v,.5))

def validate(s,b,anchor,j,w):
    if w is None: return confirm_peak(s,b,j)
    z=contrast(s,b,anchor,w,only=j)[0][j]
    return norm.sf(z) if np.isfinite(z) else 1.

def generate(seed,ratio,rare,bg,dist,rm,hetero=False,null=False):
    rng=np.random.default_rng(seed); common=int(rng.integers(N)); rc=common^int(np.bitwise_or.reduce(rng.choice(MASK,dist,replace=False)))
    if hetero:
        e=rng.uniform(.06,.14,D); dif=(IDX[:,None]&MASK)!=0
        t=np.prod(np.where(dif,e,1-e),axis=1)
    else:t=.1**POP*.9**(D-POP)
    rt=rm**POP*(1-rm)**(D-POP)
    mu=bg+rare*ratio*t[IDX^common]+(0 if null else rare*rt[IDX^rc]);
    s,b,v,w=rng.poisson(mu),rng.poisson(bg,size=N),rng.poisson(mu),rng.poisson(bg,size=N)
    return s,b,v,w,common,rc

def fitted_product(s,b,anchor):
    # Global baseline: estimate a single independent-bit template from excess marginals.
    e=(s-b).astype(float); total=e.sum()
    if total<=0:return int(np.argmax(score(s,b)))
    dif=((IDX[:,None]^anchor)&MASK)!=0
    q=np.clip((e@dif)/total,1e-6,1-1e-6)
    t=np.prod(np.where(dif,q,1-q),axis=1)
    var=np.sqrt(np.maximum(s+.35**2*s[NEI].sum(1)+b+.35**2*b[NEI].sum(1),1))
    z=smooth(e-total*t)/var;z[anchor]=-np.inf
    return int(np.argmax(z))

def run(seed,ratio,rare,bg,dist,rm,hetero=False,null=False):
    s,b,v,w,c,r=generate(seed,ratio,rare,bg,dist,rm,hetero,null)
    a=int(np.argmax(smooth(s-b))); z=np.stack([contrast(s,b,a,wt)[0] for wt in (0.,1.)])
    a,j,weight=screen(s,b,anchor=a,z=z); a0,j0,w0=screen(s,b,(0.,),anchor=a,z=z[:1])
    p=validate(v,w,a,j,weight); p0=validate(v,w,a0,j0,w0)
    jj=int(local(smooth(s-b),2)[1]); pl=confirm_peak(v,w,jj)
    methods={'shoulder_pooled':(j,p,weight),'shoulder_single':(j0,p0,w0),'local':(jj,pl,None),'template_true_width':(int(pursuit(s,b,2,.1)[1]),np.nan,None),'template_wrong_width':(int(pursuit(s,b,2,.05)[1]),np.nan,None),'fitted_product':(fitted_product(s,b,a),np.nan,None)}
    for name,(k,p,wt) in methods.items():
        near=POP[k^r]<=1
        yield dict(seed=seed,ratio=ratio,rare=rare,bg=bg,dist=dist,rm=rm,hetero=hetero,null=null,method=name,exact=int(k==r),within1=int(near),accepted=int(p<=.05) if np.isfinite(p) else np.nan,confirmed_rare=int(p<=.05 and near) if np.isfinite(p) else np.nan,off_mode=int(POP[k^r]>1),valid_p=p,anchor_correct=int(a==c),weight=wt)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reps',type=int,default=30);ap.add_argument('--output',default='shoulder_shard_runs.tsv');ap.add_argument('--resume',action='store_true');args=ap.parse_args();rows=[]
    if args.resume and Path(args.output).exists(): rows=pd.read_csv(args.output,sep='\t').to_dict('records')
    done={(r['ratio'],r['rare'],r['bg'],r['dist'],r['rm'],r['hetero'],r['null'],r['seed']) for r in rows}
    cases=[(10000,100,2,d,.1,h,False) for d in (3,4,5,6,8,10) for h in (False,True)]+[(10000,300,2,d,.1,False,False) for d in (3,4,5,6)]+[(10000,100,2,6,.1,h,True) for h in (False,True)]+[(10000,300,2,d,.2,False,False) for d in (4,6,8,10)]
    for case in cases:
        for seed in range(args.reps):
            if (*case,20261215+seed) not in done: rows.extend(run(20261215+seed,*case))
        df=pd.DataFrame(rows);df.to_csv(args.output,sep='\t',index=False)
        print(case,df[(df.ratio==case[0])&(df.rare==case[1])&(df.bg==case[2])&(df.dist==case[3])&(df.rm==case[4])&(df.hetero==case[5])&(df.null==case[6])].groupby('method')[['within1','accepted','confirmed_rare']].mean().round(3).to_dict('index'),flush=True)
    df.groupby(['ratio','rare','bg','dist','rm','hetero','null','method'])[['exact','within1','accepted','confirmed_rare','anchor_correct']].mean().to_csv(Path(args.output).with_name('shoulder_shard_summary.tsv'),sep='\t')
if __name__=='__main__':main()
