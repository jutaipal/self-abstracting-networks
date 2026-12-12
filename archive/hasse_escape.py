#!/usr/bin/env python3
"""Hasse search on the same 8-bit synthetic benchmarks as hasse_pruning_benchmark.
All models use noisy stored observations; true outputs are evaluation-only.
Parent/contrast is an exact invertible change of coordinates on a sibling pair.
Contrasts are expanded back to the original two set neurons before scoring cost.
Complexity = coefficient + literals, not full bit-level MDL.
"""
import argparse, csv, time
import numpy as np
from threadpoolctl import threadpool_limits
from hasse_pruning_benchmark import X,P,F,DEG,COST,ROOT,POW,PARENTS,LEAF,target,rmse,ridge,LAM
N=len(P)
CHILDREN=np.where(P==2,np.arange(N)[:,None]-2*POW,-1)
# all parent/free-coordinate splits (S = S0 disjoint union S1)
par,bit=np.where(P==2); lo=CHILDREN[par,bit]; hi=lo+POW[bit]
LEVELS=[np.flatnonzero(DEG==i) for i in range(9)]

def unique(a):return np.unique(a[a>=0])

def path(B,t,leaves,mode,rng,steps=15,beam=24,random_pool=600,start=None):
    nrm=(B*B).sum(0); active=[ROOT] if start is None else list(start); snapshots=[np.array(active)]; visited=0
    for _ in range(steps):
        Q=np.linalg.qr(B[:,active],mode='reduced')[0]; res=t-Q@(Q.T@t)
        gains=np.full(N,-np.inf); seen=np.zeros(N,bool)
        def score(ids):
            nonlocal visited
            ids=np.asarray(ids,dtype=int);new=ids[~seen[ids]]
            if len(new):
                V=B[:,new]; vn=np.maximum(0,nrm[new]-((Q.T@V)**2).sum(0)); val=(V.T@res)**2/np.maximum(vn,1e-12)/COST[new]; val[vn<1e-9]=-1;gains[new]=val;seen[new]=True;visited+=len(new)
            return gains[ids]
        if mode=='flat':score(np.arange(N))
        elif mode=='random':
            ids=np.concatenate([rng.choice(l,min(len(l),random_pool//9),replace=False) for l in LEVELS]);score(ids)
        else:
            frontier=np.unique(leaves) if mode=='up' else np.array([ROOT]);
            while len(frontier):
                g=score(frontier);best=frontier[np.argsort(-g,kind='stable')[:beam]]
                if mode=='up':frontier=unique(PARENTS[best].ravel())
                else:
                    c=CHILDREN[best];frontier=unique(np.concatenate([c.ravel(),np.where(c>=0,c+POW,-1).ravel()]))
        gains[active]=-np.inf; k=int(np.argmax(gains));
        if gains[k]<1e-10:break
        active.append(k);snapshots.append(np.array(active))
    return snapshots,visited

def refit_score(B,t,V,yv,ids,lam,reg=.003):
    # B already weighted; V and yv are held-out stored memories
    c=ridge(B[:,ids],t,np.ones(len(t)),reg); val=np.mean((V[:,ids]@c-yv)**2)
    return val+lam*COST[ids].sum()/120

def escape(B,t,V,yv,initial,rng,lam,cycles=5,proposals=12):
    """Change chart to parent/contrast, recruit jointly, invert to set graph,
    and backward-delete. Also sample random distant Hasse nodes; best retained.
    Local score uses validation memories, never hidden truth.
    """
    best=np.unique(initial); bestscore=refit_score(B,t,V,yv,best,lam); trace=[]; visits=0
    for cycle in range(cycles):
        old=best.copy(); oldscore=bestscore
        U,S,_=np.linalg.svd(B[:,best],full_matrices=False); Q=U[:,S>1e-9]; r=t-Q@(Q.T@t)
        # Exact new coordinates: parent = lo+hi; contrast = lo-hi.
        C=B[:,lo]-B[:,hi]; C-=Q@(Q.T@C); norm=(C*C).sum(0)
        gain=(C.T@r)**2/np.maximum(norm,1e-12)/(COST[lo]+COST[hi]); gain[norm<1e-9]=-1
        visits+=len(gain)
        top=np.argsort(-gain)[:proposals]; random=rng.choice(len(lo),proposals//2,replace=False)
        # Also ordinary single nodes, so comparison includes traditional swap moves.
        A=B-Q@(Q.T@B); norm2=(A*A).sum(0); gs=(A.T@r)**2/np.maximum(norm2,1e-12)/COST;gs[norm2<1e-9]=-1;visits+=N
        sing=np.argsort(-gs)[:proposals]
        candidates=[np.unique(np.r_[best,lo[k],hi[k]]) for k in np.r_[top,random]]+[np.unique(np.r_[best,k]) for k in sing]
        # Neutral lifting: child = parent - complementary sibling. Remove
        # the child, then re-express its contribution in the new coordinates.
        for child in old:
            for j in np.flatnonzero(P[child]!=2):
                parent=PARENTS[child,j]; sibling=child+(1-2*P[child,j])*POW[j]
                candidates.append(np.unique(np.r_[old[old!=child],parent,sibling]))
        # temporarily increase dimension; then prune, keeping the best across all depths
        for ids in candidates:
            while len(ids):
                sc=refit_score(B,t,V,yv,ids,lam)
                if sc<bestscore-1e-12:best,bestscore=ids.copy(),sc
                if len(ids)<=1:break
                options=[np.delete(ids,j) for j in range(len(ids)) if ids[j]!=ROOT]
                if not options:break
                # exact best one-deletion according to fit + held-out cost
                scores=[refit_score(B,t,V,yv,o,lam) for o in options];visits+=len(options)
                j=int(np.argmin(scores));ids=options[j]
                if scores[j]>sc and len(ids)<len(old):break
        change=1-len(np.intersect1d(old,best))/len(np.union1d(old,best));trace.append((cycle,bestscore,int(COST[best].sum()),change,oldscore-bestscore))
        if change==0:proposals=min(2*proposals,48)
    return best,trace,visits

def run(case,noise,seed,steps,cycles):
    rng=np.random.default_rng(seed);truth=target(case,rng);ix=rng.permutation(len(X));mem=ix[:120];test=ix[120:];tr=mem[:90];va=mem[90:]; count=rng.choice([1,2,4],len(mem),p=[.5,.3,.2]); y=np.zeros(len(X));y[mem]=truth[mem]+rng.normal(0,noise/np.sqrt(count)); w=count[:90]/count[:90].mean();B=F[tr]*np.sqrt(w[:,None]);t=y[tr]*np.sqrt(w);V=F[va];yv=y[va];allw=count/count.mean();out=[];trace=[]
    paths={}; costs={}; times={}
    for mode in ['up','down','random','flat']:
        start=time.perf_counter();ss,vis=path(B,t,LEAF[tr],mode,np.random.default_rng(seed+991),steps);paths[mode]=ss;costs[mode]=vis;times[mode]=time.perf_counter()-start
    # Random-restart control: same level-stratified sampling, eight independent paths.
    start=time.perf_counter();allss=list(paths['random']);vis=costs['random']
    for k in range(1,8):
        ss,v=path(B,t,LEAF[tr],'random',np.random.default_rng(seed+991+123*k),steps);allss+=ss;vis+=v
    paths['random8']=allss;costs['random8']=vis;times['random8']=time.perf_counter()-start+times['random']
    def row(mode,ids,lam,vis,sec):
        c=ridge(F[mem][:,ids],y[mem],allw);return dict(case=case,noise=noise,seed=seed,method=mode,lambda_cost=lam,neurons=len(ids),cost=int(COST[ids].sum()),validation_objective=refit_score(B,t,V,yv,ids,lam),test_rmse=rmse(F[test][:,ids]@c,truth[test]),visited=vis,seconds=sec,rules=','.join(map(str,ids)))
    for lam in [.03,.1,.3,1.]:
        selected={}
        for mode,ss in paths.items():
            ids=min(ss,key=lambda z:refit_score(B,t,V,yv,z,lam));selected[mode]=ids;out.append(row(mode,ids,lam,costs[mode],times[mode]))
        # Repeated re-transformation from best of all deterministic / random paths.
        initial=min(selected.values(),key=lambda z:refit_score(B,t,V,yv,z,lam));start=time.perf_counter();ids,trc,vis=escape(B,t,V,yv,initial,np.random.default_rng(seed+456),lam,cycles)
        out.append(row('retransform',ids,lam,vis+sum(costs.values()),time.perf_counter()-start+sum(times.values())))
        for cy,sc,cost,delta,gain in trc:trace.append(dict(case=case,noise=noise,seed=seed,lambda_cost=lam,cycle=cy,objective=sc,cost=cost,jaccard_distance=delta,objective_gain=gain,mode='retransform'))
        # Guarded control: all repeated moves use fit-memory objective only.
        # Held-out memory is used to choose once among the completed paths.
        start=time.perf_counter();initial2=min((z for ss in paths.values() for z in ss),key=lambda z:refit_score(B,t,B,t,z,lam))
        ids2,trc2,vis2=escape(B,t,B,t,initial2,np.random.default_rng(seed+456),lam,cycles)
        ids2=min([ids2,initial2,*selected.values()],key=lambda z:refit_score(B,t,V,yv,z,lam))
        out.append(row('guarded_retransform',ids2,lam,vis2+sum(costs.values()),time.perf_counter()-start+sum(times.values())))
        for cy,sc,cost,delta,gain in trc2:trace.append(dict(case=case,noise=noise,seed=seed,lambda_cost=lam,cycle=cy,objective=sc,cost=cost,jaccard_distance=delta,objective_gain=gain,mode='guarded_retransform'))
    return out,trace

def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);p.add_argument('--steps',type=int,default=12);p.add_argument('--cycles',type=int,default=3);p.add_argument('--output',default='hasse_escape');p.add_argument('--noise',type=float,nargs='+',default=[0,.3,.8]);a=p.parse_args();rows=[];trace=[]
    for case in ['motif','exception']:
        for noise in a.noise:
            for seed in range(a.seeds):
                r,s=run(case,noise,seed,a.steps,a.cycles);rows+=r;trace+=s;write(a.output+'_results.tsv',rows);write(a.output+'_trace.tsv',trace)
            print(case,noise,'completed',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
