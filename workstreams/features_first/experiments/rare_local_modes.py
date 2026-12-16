"""Rare-mode discovery on binary feature space; no knowledge of planted centres in search.
Poisson counts are independent across bins and discovery/confirmation. The template-pursuit
control is given the true kernel width, but not the centres or abundance.
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import binom
from pathlib import Path
D=14; N=1<<D; IDX=np.arange(N); MASK=1<<np.arange(D)
NEI=IDX[:,None]^MASK
POP=np.array([i.bit_count() for i in range(N)])
def smooth(x): return x+.35*x[NEI].sum(axis=1)
def pool(x): return x+x[NEI].sum(axis=1)
def score(s,b): return smooth(s-b)/np.sqrt(np.maximum(s+.35**2*s[NEI].sum(1)+b+.35**2*b[NEI].sum(1),1))
def top(x,k): return np.argsort(-x,kind='stable')[:k]
def nms(x,k,r=2):
    z=x.copy(); out=[]
    for _ in range(k):
        j=int(np.argmax(z)); out.append(j); z[POP[IDX^j]<=r]=-np.inf
    return np.array(out)
def local(x,k):
    good=np.all((x[:,None]>x[NEI])|((x[:,None]==x[NEI])&(IDX[:,None]<NEI)),axis=1)
    z=np.where(good,x,-np.inf); return top(z,k)
def pursuit(s,b,k,mutation):
    template=mutation**POP*(1-mutation)**(D-POP); r=(s-b).astype(float); out=[]
    var=np.sqrt(np.maximum(s+.35**2*s[NEI].sum(1)+b+.35**2*b[NEI].sum(1),1))
    for _ in range(k):
        z=smooth(r)/var; z[out]=-np.inf
        j=int(np.argmax(z)); out.append(j)
        t=template[IDX^j]; a=max(0,(r@t)/(t@t)); r-=a*t
    return np.array(out)
def holm(s,b,cand):
    a=pool(s)[cand]; v=pool(b)[cand]; p=binom.sf(a-1,a+v,.5); out=[]
    for i,j in enumerate(np.argsort(p)):
        if p[j]>.05/(len(p)-i):break
        out.append(cand[j])
    return np.array(out,dtype=int)
def peak_confirm(s,b,cand):
    # Raw excess is strictly greater than every immediate neighbour, and pooled excess is positive.
    # Conditional tests on independent Poisson bins; max p is an intersection-union test.
    a=s[cand,None]+b[NEI[cand]]; v=s[NEI[cand]]+b[cand,None]
    p=binom.sf(a-1,a+v,.5).max(axis=1)
    a=pool(s)[cand]; v=pool(b)[cand]; p=np.maximum(p,binom.sf(a-1,a+v,.5))
    out=[]
    for i,j in enumerate(np.argsort(p)):
        if p[j]>.05/(len(p)-i):break
        out.append(cand[j])
    return np.array(out,dtype=int)
def trial(seed,ratio,rare,bg,k,mutation=.10,dist=10,rare_mutation=None):
    rng=np.random.default_rng(seed); common=int(rng.integers(N))
    rare_center=common^int(np.bitwise_or.reduce(rng.choice(MASK,dist,replace=False)))
    t=mutation**POP*(1-mutation)**(D-POP)
    rm=mutation if rare_mutation is None else rare_mutation
    rt=rm**POP*(1-rm)**(D-POP)
    mu=bg+rare*ratio*t[IDX^common]+rare*rt[IDX^rare_center]
    s,b,v,w=rng.poisson(mu),rng.poisson(bg,size=N),rng.poisson(mu),rng.poisson(bg,size=N)
    e=smooth(s-b); z=score(s,b)
    methods={'global_excess':top(e,k),'global_z':top(z,k),'NMS_excess':nms(e,k),'NMS_z':nms(z,k),'NMS_z4':nms(z,k,4),'NMS_z6':nms(z,k,6),'local_excess':local(e,k),'local_z':local(z,k),'template_pursuit':pursuit(s,b,k,mutation),'template_misspecified':pursuit(s,b,k,.15),'template_too_narrow':pursuit(s,b,k,.05)}
    for name,c in methods.items():
        confirmed=holm(v,w,c); peaks=peak_confirm(v,w,c); dc=POP[confirmed^common]; dr=POP[confirmed^rare_center]
        yield dict(seed=seed,ratio=ratio,rare=rare,bg=bg,k=k,dist=dist,mutation=mutation,rare_mutation=rm,method=name,rare_recovered=int(np.any(dr<=1)),rare_exact=int(np.any(dr==0)),common_recovered=int(np.any(dc<=1)),off_mode=int(np.sum((dc>2)&(dr>2))),confirmed=len(confirmed),rare_screened=int(np.any(POP[c^rare_center]<=1)),rare_peak=int(np.any(POP[peaks^rare_center]<=1)),peak_count=len(peaks),off_peak=int(np.sum((POP[peaks^common]>2)&(POP[peaks^rare_center]>2))))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reps',type=int,default=30); ap.add_argument('--output',default='rare_local_modes_runs.tsv'); a=ap.parse_args(); rows=[]
    for ratio in [1,100,10000]:
        for rare,bg in [(100,.25),(100,2),(300,2)]:
            for k in [2,10]:
                for seed in range(a.reps): rows.extend(trial(20261215+seed,ratio,rare,bg,k))
    df=pd.DataFrame(rows); df.to_csv(a.output,sep='\t',index=False); s=df.groupby(['ratio','rare','bg','k','method']).mean(numeric_only=True).drop(columns='seed'); s.to_csv(str(Path(a.output).with_name('rare_local_modes_summary.tsv')),sep='\t'); print(s.loc[(10000,slice(None),slice(None),2),:].round(3).to_string())
if __name__=='__main__':main()
