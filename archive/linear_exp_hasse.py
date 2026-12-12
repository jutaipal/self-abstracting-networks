"""Data-free Hasse-tree residual abstraction, using affine/exponential nodes.
Teacher is a lookup graph with explicit (leaf, x, noisy value) memories.
No external labels used by fit; clean targets are used only for evaluation.
Requires numpy, scipy. Run: python linear_exp_hasse.py --seeds 5
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse, csv, json, time
import numpy as np
from scipy.optimize import least_squares

NAMES=['root']+[f'g{i}' for i in range(4)]+[f'l{i}' for i in range(16)]
RATES=np.r_[np.arange(-2.5,-.24,.25),np.arange(.25,2.51,.25)]

def mask(node, leaf):
    if node==0: return np.ones(len(leaf))
    if node<5: return (leaf//4==node-1).astype(float)
    return (leaf==node-5).astype(float)

def columns(node,kind,x,leaf,rate=1.):
    m=mask(node,leaf)
    if kind=='C': return m[:,None]
    if kind=='L': return np.column_stack((m,m*x))
    return (m*np.exp(rate*x))[:,None]

def predict(terms,p,x,leaf):
    y=np.zeros(len(x)); j=0
    for node,kind in terms:
        k=1 if kind=='C' else 2
        if kind=='E': y+=columns(node,kind,x,leaf,p[j+1])[:,0]*p[j]
        else: y+=columns(node,kind,x,leaf)@p[j:j+k]
        j+=k
    return y

def fit_joint(terms,p,x,leaf,y):
    if not terms: return np.zeros(0), y.copy()
    lo=[];hi=[]
    for node,kind in terms:
        lo.extend([-np.inf] if kind=='C' else [-np.inf,-3.0 if kind=='E' else -np.inf]);hi.extend([np.inf] if kind=='C' else [np.inf,3.0 if kind=='E' else np.inf])
    def fun(p): return predict(terms,p,x,leaf)-y
    def jac(p):
        J=[];j=0
        for n,k in terms:
            if k=='E':
                a=columns(n,k,x,leaf,p[j+1])[:,0];J.extend([a,p[j]*x*a]);j+=2
            else:
                J.extend(columns(n,k,x,leaf).T);j+=1 if k=='C' else 2
        return np.column_stack(J)
    if not any(k=='E' for _,k in terms):
        A=np.column_stack([columns(n,k,x,leaf) for n,k in terms]); p=np.linalg.lstsq(A,y,rcond=None)[0]
    else:
        opt=least_squares(fun,p,bounds=(lo,hi),jac=jac,max_nfev=35,ftol=1e-8,xtol=1e-8,gtol=1e-8);p=opt.x
    return p,-fun(p)

def cost(res,terms):
    # BIC-like fit cost + explicit model-selection cost (nats); not full MDL.
    n=len(res); k=sum(1 if t=='C' else 2 for _,t in terms)
    return n*np.log(max(np.mean(res**2),1e-12))+k*np.log(n)+2*len(terms)*np.log(63)

def search(x,leaf,y,mode):
    nodes=list(range(21)) if mode!='leaf_only' else list(range(5,21))
    kinds={'constant':['C'],'linear':['L'],'exponential':['E'],'both':['L','E'],'leaf_only':['L','E']}[mode]
    # Candidate dictionary. Only rates are discretized during proposals; accepted rates are refined.
    dictionary=[]
    for n in nodes:
        if mask(n,leaf).sum()<3: continue
        for k in kinds:
            for d in (RATES if k=='E' else [0.]): dictionary.append((n,k,d,columns(n,k,x,leaf,d)))
    terms=[];p=np.zeros(0);res=y.copy();score=cost(res,terms);trace=[]
    for step in range(12):
        # A candidate competes on residual error after allowing current amplitudes to readjust.
        basis=[];j=0
        for n,k in terms:
            basis.append(columns(n,k,x,leaf,p[j+1] if k=='E' else 0.))
            j+=1 if k=='C' else 2
        Q=np.zeros((len(y),0))
        if basis:
            u,s,_=np.linalg.svd(np.column_stack(basis),full_matrices=False); Q=u[:,s>s[0]*1e-10]
        candidates=[]
        for n,k,d,A in dictionary:
            if (n,k) in terms: continue
            B=A-Q@(Q.T@A)
            b=np.linalg.lstsq(B,res,rcond=1e-8)[0]
            rr=res-B@b
            sc=cost(rr,terms+[(n,k)])
            # Initialize coefficient with local fit, avoids large cancellation for nearly redundant columns.
            b0=np.linalg.lstsq(A,res,rcond=None)[0]
            init=np.r_[p,b0,d] if k=='E' else np.r_[p,b0]
            candidates.append((sc,n,k,init))
        if not candidates: break
        candidates.sort(key=lambda t:t[0]); best=None; tested=set()
        for _,n,k,init in candidates:
            if (n,k) in tested: continue
            tested.add((n,k));tt=terms+[(n,k)]
            pp,rr=fit_joint(tt,init,x,leaf,y);cc=cost(rr,tt)
            if best is None or cc<best[0]: best=cc,tt,pp,rr
            if len(tested)>=1: break
        cc,tt,pp,rr=best
        if cc>=score-1e-6: break
        # All original memory outputs are preserved exactly while residual neurons remain.
        inv=np.max(np.abs(predict(tt,pp,x,leaf)+rr-y))
        trace.append(dict(step=len(trace)+1,action='add',node=NAMES[tt[-1][0]],kind=tt[-1][1],score=cc,residual_rmse=np.sqrt(np.mean(rr**2)),invariance=inv))
        terms,p,res,score=tt,pp,rr,cc
    # Backward cleanup: a new general term can make an earlier exception redundant.
    while terms:
        best=None; j=0
        for i,(n,k) in enumerate(terms):
            width=1 if k=='C' else 2
            tt=terms[:i]+terms[i+1:]
            pp,rr=fit_joint(tt,np.delete(p,np.arange(j,j+width)),x,leaf,y);j+=width
            cc=cost(rr,tt)
            if best is None or cc<best[0]: best=cc,tt,pp,rr,n,k
        cc,tt,pp,rr,n,k=best
        if cc>=score-1e-6: break
        inv=np.max(np.abs(predict(tt,pp,x,leaf)+rr-y))
        trace.append(dict(step=len(trace)+1,action='remove',node=NAMES[n],kind=k,score=cc,residual_rmse=np.sqrt(np.mean(rr**2)),invariance=inv))
        terms,p,res,score=tt,pp,rr,cc
    return terms,p,trace

def data(seed,family,noise):
    rng=np.random.default_rng(seed)
    a=rng.uniform(.8,1.3);b=rng.uniform(.8,1.5);d=rng.uniform(1.0,1.8)
    def truth(x,leaf):
        y=np.zeros(len(x))
        if family in ('linear','mixed'): y+=a-b*x
        if family in ('exp','mixed'): y+=a*np.exp(d*x)
        y+=(leaf//4==2)*(-.65+.9*x)+(leaf==5)*1.2
        return y
    # Entire fourth leaf of every group withheld, as well as fresh x for observed leaves.
    leaves=np.repeat([i for i in range(16) if i%4!=3],24)
    x=rng.uniform(-1,1,len(leaves)); clean=truth(x,leaves)
    y=clean+rng.normal(0,noise,len(x))
    testleaf=np.repeat(np.arange(16),256);testx=rng.uniform(-1,1,len(testleaf));testy=truth(testx,testleaf)
    return x,leaves,y,testx,testleaf,testy

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=5);ap.add_argument('--output',default='linear_exp_hasse.tsv');args=ap.parse_args()
    rows=[];traces=[]
    for family in ['linear','exp','mixed']:
        for noise in [0.,.1]:
            for seed in range(args.seeds):
                x,l,y,tx,tl,ty=data(seed,family,noise)
                for mode in ['constant','linear','exponential','both','leaf_only']:
                    start=time.perf_counter();terms,p,trace=search(x,l,y,mode);pred=predict(terms,p,tx,tl);err=pred-ty;unseen=tl%4==3
                    rows.append(dict(family=family,noise=noise,seed=seed,mode=mode,params=len(p),nodes=len(terms),rmse=np.sqrt(np.mean(err**2)),unseen_leaf_rmse=np.sqrt(np.mean(err[unseen]**2)),memory_rmse=np.sqrt(np.mean((predict(terms,p,x,l)-y)**2)),root=''.join(k for n,k in terms if n==0),exception=int(any(n==10 for n,k in terms)),seconds=time.perf_counter()-start,structure=json.dumps([(NAMES[n],k) for n,k in terms])))
                    for tr in trace: traces.append(dict(family=family,noise=noise,seed=seed,mode=mode,**tr))
                print(family,noise,seed, 'done',flush=True)
                for path,rr in [(args.output,rows),(args.output.replace('.tsv','_trace.tsv'),traces)]:
                    with open(path,'w') as f:
                        w=csv.DictWriter(f,fieldnames=rr[0].keys(),delimiter='\t');w.writeheader();w.writerows(rr)
    for path,rr in [(args.output,rows),(args.output.replace('.tsv','_trace.tsv'),traces)]:
        with open(path,'w') as f:
            w=csv.DictWriter(f,fieldnames=rr[0].keys(),delimiter='\t');w.writeheader();w.writerows(rr)
if __name__=='__main__':main()
