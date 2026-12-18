#!/usr/bin/env python3
"""Numerical matrix benchmark follow-up: train-only screened BIC or independent confirmation.
The generator and baseline search functions are copied from the archived overnight runner.
Only pair_candidates gains an optional support argument (default unchanged).
No neural dependencies. Run: OPENBLAS_NUM_THREADS=1 python prune.py --out results
"""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(name,"1")
import argparse,csv,json,math,time
from pathlib import Path
import numpy as np
from scipy.linalg import qr
from scipy.stats import t
D = 256
MASK = 0xffffffff


def data(seed, condition):
    # Exact order of random draws in matrix_interactions/experiment.js.
    state = seed & MASK
    for _ in range(2):
        state = ((state ^ (state >> 16)) * 0x45d9f3b) & MASK
    state ^= state >> 16
    def uniform():
        nonlocal state
        state = (1664525 * state + 1013904223) & MASK
        return (state + .5) / 4294967296
    ids = list(range(D))
    for i in range(D-1, 0, -1):
        j = int(uniform() * (i+1))
        ids[i], ids[j] = ids[j], ids[i]
    ids = ids[:48]
    beta = np.array([0. if i % 6 == 5 else (-1. if uniform() < .5 else 1.) * (2+2*uniform()) for i in range(48)])
    pairs = [sorted((ids[a], ids[b])) for a,b in [(0,2),(6,12),(24,36),(1,4),(7,13),(25,37)]]
    gamma = np.array([5.,-5.,6.,0.,0.,0.])
    freq = np.full(D,.008)
    for i,j in enumerate(ids):
        freq[j] = .008+.5*(i+1)**(-1.25)
    def sample(n):
        X = np.empty((n,D), np.float32)
        y = np.empty(n, np.float32)
        t = np.empty(n, np.float32)
        for k in range(n):
            z = np.fromiter((uniform() < p for p in freq), dtype=np.float32, count=D)
            if condition == 'enriched':
                for (a,b),p in zip(pairs,[.04,.016,.006,.04,.016,.006]):
                    if uniform() < p:
                        z[a] = z[b] = 1
            true = sum(float(v)*float(z[j]) for j,v in zip(ids,beta)) + sum(float(v)*float(z[a])*float(z[b]) for (a,b),v in zip(pairs,gamma))
            eps = 2*math.sqrt(-2*math.log(uniform()))*math.cos(2*math.pi*uniform())
            X[k],y[k],t[k] = z,true+eps,true
        return X,y,t
    return [sample(n) for n in (6000,1500,2000)],ids,beta,pairs,gamma

OPS=SOLVES=CANDIDATES=0
STOP=False
class StopRun(Exception): pass
def charge(n):
    global OPS
    OPS+=int(n)
def solve(G,h):
    global SOLVES
    SOLVES+=1
    n=len(G);charge(2*n**3/3+2*n*n)
    return np.linalg.solve(G,h)

def features(x,bank,pairs):
    x=x.astype(np.float64,copy=False)
    parts=[np.ones((len(x),1)),x[:,bank]]
    if len(pairs):
        a,b=np.asarray(pairs).T;parts.append(x[:,a]*x[:,b])
    return np.column_stack(parts)

def ridge(F,y,lam=1):
    charge(2*len(F)*F.shape[1]**2+2*F.size);G=F.T@F;G.flat[::len(G)+1]+=lam;G[0,0]-=lam
    return solve(G,F.T@y)

def score(x,r):
    charge(3*x.size);c=x.sum(0);s=np.abs(x.T@(r-r.mean()))/np.sqrt(np.maximum(c*(1-c/len(r)),1));s[c<4]=-1
    return s

def grow(x,y,budget=64,recursive=True):
    bank=[];r=y.copy();rounds=4 if recursive else 1
    for _ in range(rounds):
        s=score(x,r);s[bank]=-np.inf;bank.extend(np.argsort(-s,kind='stable')[:budget//rounds].tolist());f=features(x,bank,[]);r=y-f@ridge(f,y,5);charge(2*f.size)
    return bank

def pair_candidates(x,r,bank,allow_new=False,min_support=8):
    global CANDIDATES
    out=[];seen=set();bs=set(bank)
    for a in bank:
        ix=x[:,a]>0;na=ix.sum()
        if not na:continue
        z=x[ix];rr=r[ix];charge(3*z.size+len(x));c=z.sum(0);h=z.T@rr
        for b in range(D):
            if a==b or (not allow_new and b not in bs) or c[b]<min_support or na-c[b]<4:continue
            key=tuple(sorted((a,b)))
            if key in seen:continue
            seen.add(key);CANDIDATES+=1;charge(12);s=abs(h[b]-c[b]*rr.mean())/math.sqrt(max(c[b]*(1-c[b]/na),1));out.append((s,key))
    return [p for _,p in sorted(out,key=lambda x:-x[0])]

def extend(x,y,v,vy,bank,conditional=False):
    bank=list(bank);f=features(x,bank,[]);r=y-f@ridge(f,y);charge(2*f.size)
    if conditional:
        for a,b in pair_candidates(x,r,bank,True):
            if a in bank and b in bank:continue
            for j in (a,b):
                if j not in bank:bank.append(j)
            if len(bank)>=72:break
        f=features(x,bank,[]);r=y-f@ridge(f,y);charge(2*f.size)
    candidates=pair_candidates(x,r,bank)[:16];pairs=[]
    # Cache all sufficient statistics once; exact subset ridge refits.
    F0=features(x,bank,candidates);V0=features(v,bank,candidates);charge(2*len(F0)*F0.shape[1]**2+2*F0.size);G=F0.T@F0;h=F0.T@y;G.flat[::len(G)+1]+=1;G[0,0]-=1
    base=list(range(1+len(bank)));selected=[]
    def trial(indices):
        k=base+[len(base)+i for i in indices];b=solve(G[np.ix_(k,k)],h[k]);charge(2*len(V0)*len(k));return np.mean((V0[:,k]@b-vy)**2),b
    best,b=trial([])
    for _ in range(6):
        if STOP:raise StopRun
        choices=[(trial(selected+[i]),i) for i in range(len(candidates)) if i not in selected]
        if not choices:break
        (loss,newb),i=min(choices,key=lambda z:z[0][0])
        if loss>=best-.001:break
        selected.append(i);best,b=loss,newb
    return bank,[candidates[i] for i in selected],b

def screened_pool(x,y,min_support=8):
    """Training-only analogous to original conditional extension."""
    bank=grow(x,y)
    f=features(x,bank,[]);r=y-f@ridge(f,y);charge(2*f.size)
    for a,b in pair_candidates(x,r,bank,True,min_support):
        if a in bank and b in bank:continue
        for j in (a,b):
            if j not in bank:bank.append(j)
        if len(bank)>=72:break
    f=features(x,bank,[]);r=y-f@ridge(f,y);charge(2*f.size)
    pairs=pair_candidates(x,r,bank,False,min_support)[:16]
    return bank,pairs

def estimable(F):
    """Retain intercept and full-rank centered columns via pivoted QR."""
    n,p=F.shape;charge(2*n*(p-1)**2+2*n*(p-1))
    Z=F[:,1:]-F[:,1:].mean(0)
    _,R,p=qr(Z,mode='economic',pivoting=True)
    v=np.abs(np.diag(R))
    tol=(v.max() if len(v) else 0)*max(Z.shape)*np.finfo(float).eps
    return [0]+sorted((p[:int((v>tol).sum())]+1).tolist())

def ols(F,y):
    """Full-rank OLS; return RSS and t statistics (intercept excluded from selection)."""
    n,p=F.shape;charge(2*n*p*p+4*n*p+3*p**3+2*n)
    G=F.T@F;h=F.T@y
    c=np.linalg.solve(G,h);r=y-F@c
    rss=float(r@r);df=len(y)-len(c)
    variance=np.maximum(np.diag(np.linalg.inv(G))*rss/df,0)
    return rss,c, c/np.sqrt(np.maximum(variance,1e-30)),df

def bic_subset(F,y):
    """Training-only backward exact BIC on a screened dictionary.
    Screening and BIC reuse train; results are predictive, not calibrated p-values.
    """
    k=estimable(F);n=len(y)
    while len(k)>1:
        rss,coef,stat,df=ols(F[:,k],y)
        # In full-rank OLS, increase in RSS on dropping term j is t_j^2 * sigma^2.
        j=1+int(np.argmin(stat[1:]**2))
        newrss=rss*(1+stat[j]**2/df)
        if n*np.log(newrss/rss)>=np.log(n):break
        k.pop(j)
    return k

def holm_subset(F,y,alpha=.05):
    """Independent validation tests; nonestimable terms are never called.
    Adjust across all screened terms, including nonestimable terms (p=1).
    Tests are conditional on the screened model and OLS assumptions, not
    a guarantee against omitted-variable effects or a global discovery claim.
    """
    k=estimable(F);_,_,stat,df=ols(F[:,k],y)
    p=np.ones(F.shape[1]-1)
    identifiable=np.ones(F.shape[1],dtype=bool)
    if len(k)!=F.shape[1]:
        n,q=F.shape;charge(4*n*q*q+8*q**3)
        _,sigma,Vt=np.linalg.svd(F,full_matrices=False)
        null=Vt[sigma<=sigma.max()*max(F.shape)*np.finfo(float).eps]
        # Pivoted QR alone can select a representative of an aliased group.
        # Do not claim individual coefficients in any such group.
        if len(null):identifiable=np.max(np.abs(null),axis=0)<1e-8
    for j,v in zip(k[1:],stat[1:]):
        if identifiable[j]:p[j-1]=2*t.sf(abs(v),df)
    chosen=[0]
    for i,j in enumerate(np.argsort(p)):
        if p[j]>alpha/(len(p)-i):break
        chosen.append(int(j)+1)
    return sorted(chosen)

def refit(x,y,bank,pairs,k):
    m=len(bank)
    newbank=[bank[j-1] for j in k if 1<=j<=m]
    newpairs=[pairs[j-m-1] for j in k if j>m]
    F=features(x,newbank,newpairs)
    return newbank,newpairs,ridge(F,y)

def evaluate_structure(result,test,ids,beta,pairs,gamma):
    bank,pp,b=result;x,y,truth=test
    pred=features(x,bank,pp)@b
    main=np.zeros(D);main[bank]=b[1:1+len(bank)]
    pairfit={tuple(p):float(c) for p,c in zip(pp,b[1+len(bank):])}
    exact_main={int(j) for j,z in zip(ids,beta) if z!=0}
    exact_pair={tuple(p) for p,z in zip(pairs,gamma) if z!=0}
    mt=np.zeros(D);mt[ids]=beta
    def recovered(z,v):return int(z!=0 and .5<=v/z<=1.5)
    pr=[pairfit.get(tuple(p),0.) for p in pairs]
    return dict(excess_mse=float(np.mean((pred-truth)**2)),raw_mse=float(np.mean((pred-y)**2)),
                recovered_main=sum(recovered(z,v) for z,v in zip(mt,main)),
                recovered_pair=sum(recovered(z,v) for z,v in zip(gamma,pr)),
                selected_true_main=len(set(bank)&exact_main),selected_null_main=len(set(bank)-exact_main),
                selected_true_pair=len(set(pairfit)&exact_pair),selected_null_pair=len(set(pairfit)-exact_pair),
                parameters=len(b),pair1=pr[0],pair2=pr[1],pair3=pr[2],
                null_main_rms=float(np.sqrt(np.mean(main[mt==0]**2))),
                null_pair_control_rms=float(np.sqrt(np.mean(np.array(pr[3:])**2))))

def main():
    global OPS,SOLVES,CANDIDATES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first',type=int,default=91001)
    p.add_argument('--last',type=int,default=91020)
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in range(a.first,a.last+1):
        for condition in ('enriched','natural'):
            splits,ids,beta,pairs,gamma=data(seed,condition)
            x,y,_=splits[0];v,vy,_=splits[1]
            x=x.astype(float);y=y.astype(float);v=v.astype(float);vy=vy.astype(float)
            OPS=SOLVES=CANDIDATES=0;start=time.perf_counter()
            model=extend(x,y,v,vy,grow(x,y),True)
            elapsed=time.perf_counter()-start
            def row(method,model,elapsed,flops):
                z=evaluate_structure(model,splits[2],ids,beta,pairs,gamma)
                support=[int((x[:,i]*x[:,j]).sum()) for i,j in pairs[:3]]
                rows.append(dict(seed=seed,condition=condition,method=method,fit_seconds=elapsed,estimated_fit_flops=flops,
                                 support1=support[0],support2=support[1],support3=support[2],**z))
            row('conditional_original',model,elapsed,OPS)
            for support in (8,3):
                OPS=SOLVES=CANDIDATES=0;start=time.perf_counter();bank,pp=screened_pool(x,y,support)
                F=features(x,bank,pp);V=features(v,bank,pp)
                poolseconds=time.perf_counter()-start;poolops=OPS
                for name,selector in [('all',lambda: list(range(F.shape[1]))),
                                      ('bic',lambda:bic_subset(F,y)),
                                      ('holm',lambda:holm_subset(V,vy))]:
                    OPS=0;start=time.perf_counter();k=selector();model=refit(x,y,bank,pp,k)
                    elapsed=poolseconds+time.perf_counter()-start
                    row(f'{name}_s{support}',model,elapsed,poolops+OPS)
            print(seed,condition,'complete',flush=True)
    def write(path,r):
        with path.open('w') as f:
            w=csv.DictWriter(f,fieldnames=r[0].keys(),delimiter='\t');w.writeheader();w.writerows(r)
    write(a.out/'runs.tsv',rows)
    means=[]
    for cohort,lo,hi in [('all',a.first,a.last),('prior',91001,91008),('fresh',91009,a.last)]:
        for cond in ('enriched','natural'):
            for method in sorted({r['method'] for r in rows}):
                g=[r for r in rows if r['condition']==cond and r['method']==method and lo<=r['seed']<=hi]
                if not g:continue
                keys=[k for k in g[0] if k not in ('seed','condition','method')]
                means.append(dict(cohort=cohort,condition=cond,method=method,n=len(g),**{k:float(np.mean([r[k] for r in g])) for k in keys}))
    write(a.out/'means.tsv',means)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,last=a.last,n_runs=len(rows),numpy=np.__version__,note='All model selection train or validation only; same fixed test as original; new methods all train-only refit. No true parameters used before evaluation.'),indent=2)+'\n')

if __name__=='__main__':main()
