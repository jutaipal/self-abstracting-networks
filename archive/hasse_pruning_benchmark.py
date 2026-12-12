#!/usr/bin/env python3
"""Controlled set-neuron benchmark. Only stored noisy memories are used in
compression. Hidden truth and withheld combinations are evaluation-only.

Each neuron is a Boolean partial-assignment indicator (a conjunction), with
linear output; it can be compiled to one ReLU on binary inputs. The Hasse
cover relation deletes one literal. All competitors have the same dictionary.
The original teacher is an exact-match lookup of noisy sample means. Pruning
starts from a dense ridge replay fit of the complete dictionary, so pruning
has access to broad features too. Model selection uses disjoint stored memory
patterns; refit on all stored patterns after selection. No test tuning.

Costs are one coefficient plus one unit per specified literal (not bits/MDL).
"""
import argparse, csv, itertools, time
import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

D=8
X=np.array(list(itertools.product([0,1],repeat=D)),dtype=np.int8)
P=np.array(list(itertools.product([0,1,2],repeat=D)),dtype=np.int8)
DEG=(P!=2).sum(1); COST=DEG+1
# All nodes available, except high-order nodes with zero support in the fit.
F=np.all((X[:,None,:]==P[None,:,:])|(P[None,:,:]==2),axis=2).astype(float)
ROOT=int(np.flatnonzero(DEG==0)[0]); POW=3**np.arange(D-1,-1,-1)
PARENTS=np.where(P!=2,np.arange(len(P))[:,None]+(2-P)*POW,-1)
LEAF=(X*POW).sum(1)
KS=[4,8,16,32,64,128,256,512,1024]
LAM=[0,.03,.1,.3,1.,3.]

def rmse(a,b):return float(np.sqrt(np.mean((a-b)**2)))

def ridge(A,y,weight,reg=.003):
    B=A*np.sqrt(weight[:,None]); t=y*np.sqrt(weight)
    if B.shape[1]>B.shape[0]:
        G=B@B.T; G.flat[::len(G)+1]+=reg
        return B.T@solve(G,t,assume_a='pos',check_finite=False)
    G=B.T@B; G.flat[::len(G)+1]+=reg
    return solve(G,B.T@t,assume_a='pos',check_finite=False)

def target(case,rng):
    q=rng.permutation(D); z=X[:,q].copy(); z^=rng.integers(0,2,size=D,dtype=np.int8)
    a,b,c,d,e,f,g,h=z.T.astype(float)
    if case=='motif':
        # Short additive / cooperative grammar, plus an antagonistic interaction.
        y=.7+1.4*a+2.2*b*c-1.6*d*e+.9*f*g*h
    else:
        # General context rule plus genuine, relatively rare exceptions.
        y=.3+1.5*a*b-1.4*c*d+1.8*e*f*g-2.8*a*b*c*h
    return (y-y.mean())/y.std()

def prune(A,y,weight,method,initial=None):
    mass=weight@A; ids=np.flatnonzero(mass>0) if initial is None else np.sort(initial.copy()); available=np.zeros(len(P),bool)
    snapshots=[]; kset=sorted(KS,reverse=True)
    for k in kset:
        if len(ids)<k:continue
        while len(ids)>k:
            w=ridge(A[:,ids],y,weight)
            score=np.abs(w)*np.sqrt(mass[ids]/weight.sum())
            if method in ('cost_prune','hasse_prune'):
                score/=np.sqrt(COST[ids])
            if method=='hasse_prune':
                available[:]=False;available[ids]=True
                parents=PARENTS[ids]; good=(parents>=0)&available[np.maximum(parents,0)]
                # Approximate locally compensated deletion: transfer the fitted
                # portion of a child's indicator to the best surviving parent.
                ratio=np.where(good,mass[ids,None]/np.maximum(mass[np.maximum(parents,0)],1e-12),0)
                score*=np.sqrt(np.maximum(0,1-np.max(ratio,axis=1)))
            score[ids==ROOT]=np.inf
            keep=max(k,int(len(ids)*.75)); ids=np.sort(ids[np.argsort(-score,kind='stable')[:keep]])
        snapshots.append(ids.copy())
    return snapshots

def forward(A,y,weight,leaves,method,beam=24,steps=32):
    # OMP with identical score and refit for both search variants. Hasse
    # searches up from stored singleton patterns rather than all nodes.
    B=A*np.sqrt(weight[:,None]);t=y*np.sqrt(weight);norm=(B*B).sum(0)
    active=[ROOT]; Q=np.empty((len(y),0)); snapshots=[]; visited=0
    for step in range(1,steps+1):
        Q=np.linalg.qr(B[:,active],mode='reduced')[0];res=t-Q@(Q.T@t)
        gains=np.full(len(P),-np.inf)
        def score(ids):
            nonlocal visited
            ids=np.asarray(ids,dtype=int);new=ids[np.isneginf(gains[ids])]
            if len(new):
                V=B[:,new]; vn=np.maximum(0,norm[new]-((Q.T@V)**2).sum(0))
                vals=(V.T@res)**2/np.maximum(vn,1e-12)/COST[new]
                vals[vn<1e-9]=-1;gains[new]=vals;visited+=len(new)
            return gains[ids]
        if method=='flat':
            candidates=np.arange(len(P));score(candidates)
        else:
            frontier=np.unique(leaves); candidates=[]
            while len(frontier):
                g=score(frontier); order=np.argsort(-g,kind='stable')[:beam]; best=frontier[order];candidates.extend(best.tolist())
                nxt=PARENTS[best].ravel();frontier=np.unique(nxt[nxt>=0])
            candidates=np.unique(candidates)
        gains[active]=-np.inf
        pick=int(candidates[np.argmax(gains[candidates])]); gain=gains[pick]
        if not np.isfinite(gain) or gain<1e-10:break
        active.append(pick)
        if len(active) in KS or len(active)<=12: snapshots.append(np.array(active))
    return snapshots,visited

def run(case,noise,seed,beam=24):
    rng=np.random.default_rng(seed);truth=target(case,rng);ix=rng.permutation(len(X));mem=ix[:120];test=ix[120:]; tr=mem[:90];va=mem[90:]
    # Unequal sampling: each stored pattern represents 1, 2 or 4 observations.
    count=rng.choice([1,2,4],len(mem),p=[.5,.3,.2]); stored=truth[mem]+rng.normal(0,noise/np.sqrt(count));
    y=np.zeros(len(X));y[mem]=stored; weights=np.zeros(len(X));weights[mem]=count
    A=F[tr];w=weights[tr];w=w/w.mean();allw=weights[mem]/weights[mem].mean();out=[];paths=[]
    for method in ['prune','cost_prune','hasse_prune','flat','hasse_up','flat_hybrid','hasse_hybrid']:
        start=time.perf_counter(); visited=0
        if method in ('flat','hasse_up','flat_hybrid','hasse_hybrid'):
            ss,visited=forward(A,y[tr],w,LEAF[tr],'flat' if method.startswith('flat') else 'hasse_up',beam)
            if method.endswith('hybrid'):
                # Add a backward path from the largest forward model. Same
                # conventional magnitude pruning for both hybrid controls.
                ss=ss+prune(A,y[tr],w,'prune',initial=ss[-1])
        else:ss=prune(A,y[tr],w,method)
        # All paths choose complexity using the same held-out memory objective.
        candidates=[]
        for ids in ss:
            coef=ridge(A[:,ids],y[tr],w); err=rmse(F[va][:,ids]@coef,y[va]); cost=int(COST[ids].sum())
            fit=ridge(F[mem][:,ids],y[mem],allw); pred=F[test][:,ids]@fit
            row=dict(case=case,noise=noise,seed=seed,method=method,neurons=len(ids),cost=cost,validation_rmse=err,test_rmse=rmse(pred,truth[test]),visited=visited,seconds=time.perf_counter()-start)
            candidates.append(row);paths.append(row)
        for lam in LAM:
            best=min(candidates,key=lambda r:r['validation_rmse']**2+lam*r['cost']/len(mem));out.append(dict(**best,lambda_cost=lam))
    # Original pure particular solution predicts zero on unobserved combinations.
    for lam in LAM:out.append(dict(case=case,noise=noise,seed=seed,method='memory',neurons=len(mem),cost=int(len(mem)*(D+1)),validation_rmse=np.nan,test_rmse=rmse(np.zeros(len(test)),truth[test]),visited=0,seconds=0,lambda_cost=lam))
    return out,paths

def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=10);p.add_argument('--beam',type=int,default=24);p.add_argument('--output',default='hasse_pruning');a=p.parse_args();rows=[];paths=[]
    for case in ['motif','exception']:
        for noise in [0,.3,.8]:
            for seed in range(a.seeds):
                r,s=run(case,noise,seed,a.beam);rows+=r;paths+=s
            write(a.output+'_selected.tsv',rows);write(a.output+'_paths.tsv',paths)
            print(case,noise,'completed',a.seeds,'seeds',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
