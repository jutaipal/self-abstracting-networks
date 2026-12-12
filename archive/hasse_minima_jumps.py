import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import itertools as it
import csv
from collections import defaultdict
D=4; K=4; LAM=.055; RESTARTS=16
rng0=np.random.default_rng(20261209)
def setup(d,verify=False):
    global D,X,rules,P,idx,A,combos,parents,children,splits
    D=d
    X=np.array(list(it.product([-1,1],repeat=D)))
    rules=[tuple(zip(ix,sgn)) for k in (1,2) for ix in it.combinations(range(D),k) for sgn in it.product([-1,1],repeat=k)]
    P=len(rules); idx={r:i for i,r in enumerate(rules)}
    A=np.array([np.prod([X[:,j]==s for j,s in r],axis=0) for r in rules],float).T
    combos=[np.array(list(it.combinations(range(P),k)),dtype=int).reshape(-1,k) if k else np.empty((1,0),int) for k in range(K+1)] if verify else None
    parents={i:[idx[tuple(t for t in r if t!=lit)] for lit in r] if len(r)>1 else [] for i,r in enumerate(rules)}
    children={i:[j for j in range(P) if i in parents[j]] for i in range(P)}
    splits={i:[(idx[tuple(sorted(r+((v,-1),)))],idx[tuple(sorted(r+((v,1),)))]) for v in range(D) if v not in dict(r)] if len(r)==1 else [] for i,r in enumerate(rules)}

class Profile:
    def __init__(self,x,y):
        z=A[x];z=z-z.mean(0);yc=y-y.mean();self.G=z.T@z/len(y);self.g=z.T@yc/len(y);self.base=np.mean(yc**2);self.cache={():self.base}
    def fill(self,ss):
        by=defaultdict(list)
        for s in set(ss):
            if s not in self.cache:by[len(s)].append(s)
        for k,sub in by.items():
            c=np.array(sub,dtype=int);gg=self.G[c[:,:,None],c[:,None,:]];h=self.g[c]
            b=np.einsum('bij,bj->bi',np.linalg.pinv(gg,hermitian=True,rcond=1e-10),h)
            v=np.maximum(0,self.base-np.sum(b*h,axis=1))+LAM*k
            self.cache.update(zip(sub,v))
    def __call__(self,s):
        if s not in self.cache:self.fill([s])
        return self.cache[s]

# Independent exact verifier, not accessed by the search.
def scores(x,y):
    z=A[x]; z=z-z.mean(0); yc=y-y.mean(); G=z.T@z/len(y); g=z.T@yc/len(y); base=np.mean(yc**2)
    out={():base}
    for k in range(1,K+1):
        c=combos[k]; gg=G[c[:,:,None],c[:,None,:]]; h=g[c]
        # pseudoinverse handles exactly redundant rules
        b=np.einsum('bij,bj->bi',np.linalg.pinv(gg,hermitian=True,rcond=1e-10),h)
        v=np.maximum(0,base-np.sum(b*h,axis=1))+LAM*k
        out.update(zip(map(tuple,c),v))
    full=base-g@np.linalg.pinv(G,hermitian=True,rcond=1e-10)@g
    return out,full

def canon(s):return tuple(sorted(set(s)))
def descend(s,score):
    s=canon(s)
    while True:
        rem=set(range(P))-set(s)
        candidates=[s]+[tuple(j for j in s if j!=i) for i in s]
        if len(s)<K:candidates.extend(canon(s+(j,)) for j in rem)
        candidates.extend(canon(tuple(t for t in s if t!=i)+(j,)) for i in s for j in rem)
        score.fill(candidates)
        b=min(candidates,key=score)
        if score(b)>=score(s)-1e-10:return s
        s=b

def hasse_proposals(s):
    t=set(s); q=set()
    for i in s:
        rest=t-{i}
        for j in parents[i]+children[i]:q.add(canon(rest|{j}))
        for pair in splits[i]:q.add(canon(rest|set(pair)))
        # sibling exchange through a parent; includes complement partition rotations
        for p in parents[i]:
            for pair in splits[p]:q.add(canon(rest|set(pair)))
            for j in children[p]:q.add(canon(rest|{j}))
    for i,j in it.combinations(s,2):
        for p in set(parents[i])&set(parents[j]):
            q.add(canon((t-{i,j})|{p}))
            for pair in splits[p]:q.add(canon((t-{i,j})|set(pair)))
    # recruit a high-level node while keeping existing rules
    if len(s)<K:
        for j in range(2*D):q.add(canon(t|{j}))
    return sorted(v for v in q if len(v)<=K and v!=s)

def random_proposal(s,rng,shape=None):
    t=set(s); rem=sorted(set(range(P))-t)
    if shape is None:
        dr=min(len(s),int(rng.integers(1,3))); ad=min(K-len(s)+dr,int(rng.integers(1,3)))
    else:dr,ad=shape
    return canon((t-set(rng.choice(s,dr,replace=False)))|set(rng.choice(rem,ad,replace=False)))

def run(method,base,score,rng):
    best=base; visited={base}; tries=0; improvements=0
    for _ in range(RESTARTS):
        hs=hasse_proposals(best)
        if method=='Hasse jumps':
            avail=[q for q in hs if q not in visited]
            if not avail:break
            q=avail[rng.integers(len(avail))]
        elif method=='Random matched jumps':
            if not hs:break
            ref=hs[rng.integers(len(hs))]; shape=(len(set(best)-set(ref)),len(set(ref)-set(best)))
            q=random_proposal(best,rng,shape)
        else:
            q=canon(rng.choice(P,int(rng.integers(1,K+1)),replace=False))
        visited.add(q); tries+=1; t=descend(q,score)
        if score(t)<score(best)-1e-10:best=t; improvements+=1
    return best,tries,improvements

def make(seed,noise):
    rng=np.random.default_rng(seed)
    # Three kinds of general rule: additive, gated interaction, and mixed signs.
    typ=seed%3
    perm=rng.permutation(D); signs=rng.choice([-1,1],D)
    u,v,w,z=[(int(j),int(signs[j])) for j in perm[:4]]
    r1=(u,);r2=tuple(sorted((v,w)));r3=tuple(sorted((u,z)))
    if typ==0:rr=[r1,(v,),(w,)]; b=np.array([1.2,-1.0,.8])
    elif typ==1:rr=[r2,r3];b=np.array([1.7,-1.5])
    else:rr=[r1,r2,r3];b=np.array([1.1,-1.6,1.3])
    f=A[:,[idx[r] for r in rr]]@b
    # biased sampling, no singleton-specific fitted parameters; original particular solution is a lookup memorizer
    weight=np.exp(.9*X[:,perm[0]]*X[:,perm[1]]+.6*X[:,perm[2]])
    chosen=rng.choice(len(X),size=10 if D==4 else 120,replace=False,p=weight/weight.sum())
    x=rng.choice(chosen,size=100 if D==4 else 360,replace=True,p=weight[chosen]/weight[chosen].sum()); y=f[x]+rng.normal(0,noise,len(x))
    return x,y,f

def fit_predict(s,x,y):
    a=np.column_stack([np.ones(len(x)),A[x][:,s]]); b=np.linalg.lstsq(a,y,rcond=None)[0]
    return np.column_stack([np.ones(len(X)),A[:,s]])@b

def main():
    rows=[]
    for dim in (4,10):
      setup(dim,verify=dim==4)
      for noise in (0.,.35,.7):
        for seed in range(30 if dim==4 else 10):
            x,y,f=make(seed,noise); held=np.setdiff1d(np.arange(len(X)),np.unique(x))
            if dim==4:
                sc,lb=scores(x,y); global_s=min(sc,key=sc.get); opt=sc[global_s]
                certified=opt<=lb+LAM*(K+1)+1e-9
            else:opt=np.nan;certified=False
            prof=Profile(x,y);start=descend((),prof);start_cache=prof.cache.copy()
            pred0=np.full(len(X),y.mean())
            for j in np.unique(x):pred0[j]=y[x==j].mean()
            rows.append([dim,noise,seed,'Memorizer',len(np.unique(x)),np.nan,np.sqrt(np.mean((pred0[held]-f[held])**2)),False,certified,0,0,0])
            methods=['Local descent','Hasse jumps','Random matched jumps','Random restarts']+(['Exact optimum'] if dim==4 else [])
            for method in methods:
                prof.cache=start_cache.copy();tries=improv=0
                if method=='Local descent':s=start;ne=len(prof.cache)
                elif method=='Exact optimum':s=global_s;ne=len(sc)
                else:
                    s,tries,improv=run(method,start,prof,np.random.default_rng(seed+928));ne=len(prof.cache)
                pred=fit_predict(s,x,y)
                rows.append([dim,noise,seed,method,len(s),prof(s),np.sqrt(np.mean((pred[held]-f[held])**2)),abs(prof(s)-opt)<1e-8,certified,ne,tries,improv])
      print('finished dimension',dim,flush=True)
    with open('/mnt/data/hasse_minima_jumps.tsv','w') as f:
        wr=csv.writer(f,delimiter='\t');wr.writerow(['dimension','noise','seed','method','rules','objective','heldout_rmse','global_within_cap','unconstrained_certified','score_evaluations','restarts','improvements']);wr.writerows(rows)
    for dim in (4,10):
      for noise in (0.,.35,.7):
        print('dimension',dim,'noise',noise,'certified',sum(r[8] for r in rows if r[0]==dim and r[1]==noise and r[3]=='Exact optimum'))
        for method in dict.fromkeys(r[3] for r in rows if r[0]==dim):
            a=[r for r in rows if r[0]==dim and r[1]==noise and r[3]==method];print(method,'rules',round(np.mean([r[4] for r in a]),2),'RMSE',round(np.mean([r[6] for r in a]),3),'hits',sum(r[7] for r in a),'evals',round(np.mean([r[9] for r in a])), 'improvements',sum(r[11] for r in a))
if __name__=='__main__':main()
