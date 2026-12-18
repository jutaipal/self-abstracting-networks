#!/usr/bin/env python3
"""CPT006: repair imperfect learned groups, and measure subsequent transfer."""
from sequence_memory import *
from collections import defaultdict

METHODS=('corrupted','raw_residual','local_swap','joint_swap','original_learned')
SIZES=(160,400)
def choose_initial(seed,A,p,T,P,order,k):
    rng=np.random.default_rng(np.random.SeedSequence([seed,2291]))
    X,V,E=[(rng.random((n,len(P)))<P).astype(float) for n in (700,250,1000)]
    f,_=true_task(X,T,P,order,'repeat');v,_=true_task(V,T,P,order,'repeat')
    y=f+rng.normal(0,1.5,len(X));vy=v+rng.normal(0,1.5,len(V))
    z,w,e=(X-p)@A,(V-p)@A,(E-p)@A
    q=pick_smallest([fit_subset(z,y,w,vy,e,s) for s in subset_space(k)]).subset
    return A[:,q],X

def run(seed,A,p,T,P,order,k):
    original,R=choose_initial(seed,A,p,T,P,order,k)
    if original.shape[1]!=2:
        raise RuntimeError(f"seed {seed}: required two initial groups, got {original.shape[1]}")
    rng=np.random.default_rng(np.random.SeedSequence([seed,7121]))
    damaged=original.copy()
    # Deliberately introduce one random swap in each learned group; use no truth.
    for j in range(2):
        a=rng.choice(np.flatnonzero(damaged[:,j]));b=rng.choice(np.flatnonzero(damaged[:,j]==0))
        damaged[a,j]=0;damaged[b,j]=1
    X,V,E,U,UV,UE=[(rng.random((n,len(P)))<P).astype(float) for n in (400,150,1600,80,100,1600)]
    f,_=true_task(X,T,P,order,'repeat');v,_=true_task(V,T,P,order,'repeat');truth,required=true_task(E,T,P,order,'repeat')
    yfull=f+rng.normal(0,1.5,len(X));vy=v+rng.normal(0,1.5,len(V))
    # New regression on same latent primitives, distinct coefficients and formula.
    def transfer_y(x):
        z=(x-P)@T;a,b=order[:2]
        return -1.8*z[:,a]+3.2*z[:,b]-3.0*z[:,a]*z[:,b]+1.4*z[:,a]**2
    ty=transfer_y(U)+rng.normal(0,1.5,len(U));tvy=transfer_y(UV)+rng.normal(0,1.5,len(UV));ttruth=transfer_y(UE)
    def F(x,B,raw=()):
        z=(x-p)@B
        if raw:z=np.column_stack((z,(x-p)[:,raw]))
        return poly(z,True)
    def fit(B,y,X,V,vy,E,raw=()):
        return fit_reference(F(X,B,raw),y,F(V,B,raw),vy,F(E,B,raw),F(R,B,raw))
    def rank(B,y,X,raw=()):
        # No validation labels enter candidate rank.
        f=F(X,B,raw);empty=np.empty((0,f.shape[1]))
        return fit_reference(f,y,empty,np.empty(0),empty,F(R,B,raw))[0]
    def swaps(B,j):
        for a in np.flatnonzero(B[:,j]):
            for b in np.flatnonzero(B[:,j]==0):
                C=B.copy();C[a,j]=0;C[b,j]=1
                yield C
    def accept(B,raw,C,rc,y,X,sl):
        a=fit(B,y,X,V[sl],vy[sl],V[:0],raw)
        b=fit(C,y,X,V[sl],vy[sl],V[:0],rc)
        d=a[1]-b[1];return float(d.mean())>max(.003,float(d.std(ddof=1)/np.sqrt(len(d))))
    rows=[]
    for n in SIZES:
        x=X[:n];y=yfull[:n]
        for method in METHODS:
            B=damaged.copy();raw=();cost=0;edits=0
            if method=='original_learned':B=original.copy()
            elif method=='raw_residual':
                # Training residual screens raw columns; max two raw corrections.
                base=fit(B,y,x,V[:0],vy[:0],x)
                rr=y-base[2];q=rank_residual_local((x-p),F(x,B),rr)
                top=tuple(sorted(np.argsort(-q)[:2]))
                if accept(B,(),B,top,y,x,slice(None)):raw=top;edits=1
                cost+=2
            elif method=='local_swap':
                for sl in (slice(0,75),slice(75,None)):
                    best=None;loss=float('inf')
                    for j in range(2):
                        for C in swaps(B,j):
                            l=rank(C,y,x);cost+=1
                            if l<loss:best=C;loss=l
                    cost+=2
                    if accept(B,(),best,(),y,x,sl):B=best;edits+=1
            elif method=='joint_swap':
                tops=[]
                for j in range(2):
                    pool=[]
                    for C in swaps(B,j):
                        pool.append((rank(C,y,x),C));cost+=1
                    tops.append([C for l,C in sorted(pool,key=lambda v:v[0])[:3]])
                pool=tops[0]+tops[1]
                for C,D in itertools.product(*tops):
                    Q=B.copy();Q[:,0]=C[:,0];Q[:,1]=D[:,1];pool.append(Q)
                best=min(pool,key=lambda C:rank(C,y,x));cost+=len(pool)+2
                if accept(B,(),best,(),y,x,slice(None)):B=best;edits=int(np.sum(np.any(B!=damaged,axis=0)))
            fit0=fit(B,y,x,V,vy,E,raw);fit1=fit(B,ty,U,UV,tvy,UE,raw)
            match=match_groups(B,T)
            jac=float(np.mean([match[j][1] for j in range(2)]))
            rows.append(dict(seed=seed,n_train=n,method=method,iid_excess=float(np.mean((fit0[2]-truth)**2)),
                future80_excess=float(np.mean((fit1[2]-ttruth)**2)),group_jaccard=jac,links_from_original=int(np.count_nonzero(B!=original)),
                corrected_links=int(np.count_nonzero(damaged!=original)-np.count_nonzero(B!=original)),
                edits=edits,active_links=int(np.count_nonzero(B))+len(raw),target_coefficients=fit0[3],
                candidate_fits=cost+1,raw_terms=len(raw)))
    return rows

def rank_residual_local(F,B,r):
    Q=np.column_stack((np.ones(len(B)),B));U,s,_=np.linalg.svd(Q,full_matrices=False);U=U[:,s>1e-8]
    F=F-U@(U.T@F)
    return abs(F.T@r)/np.maximum(np.linalg.norm(F,axis=0),1e-8)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--first',type=int,default=68802);a.add_argument('--seeds',type=int,default=8);a.add_argument('--out',type=Path,default=Path('repair_results'));a=a.parse_args()
    rows=[];skipped=[]
    for seed in range(a.first,a.first+a.seeds):
        A,p,T,P,order,k,sec=learn_source(seed)
        try:rows+=run(seed,A,p,T,P,order,k)
        except RuntimeError as e:skipped.append(str(e));print(e,flush=True);continue
        write_rows(a.out/'runs.tsv',rows);print(seed,flush=True)
    g=defaultdict(list)
    for r in rows:g[r['n_train'],r['method']].append(r)
    means=[]
    for (n,m),rr in sorted(g.items()):
        v=dict(n_train=n,method=m,n=len(rr))
        for key in ('iid_excess','future80_excess','group_jaccard','links_from_original','corrected_links','edits','active_links','target_coefficients','candidate_fits','raw_terms'):
            v[key]=float(np.mean([r[key] for r in rr]))
        means.append(v)
    write_rows(a.out/'means.tsv',means)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,n_train=SIZES,nval=150,noise=1.5,transfer_train=80,methods=METHODS,skipped=skipped),indent=2)+'\n')
if __name__=='__main__':main()
