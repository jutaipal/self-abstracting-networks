#!/usr/bin/env python3
"""CPT003: propose coordinated subset edits from residual moments before fitting.
Independent fresh seeds; identical validation budget (up to three proposals plus
incumbent) for residual, marginal, random and train-fit-ranked methods.
"""
from wake_memory import *
from benchmark import group_pairs

def propose(Z,res,space,initial,kind,rng):
    if kind=='random':
        pool=[s for s in space if s!=initial]
        return [pool[i] for i in rng.choice(len(pool),min(3,len(pool)),replace=False)],0
    k=Z.shape[1];F=poly(Z,True) if kind=='joint_moments' else Z
    F=F-F.mean(0);s=np.linalg.norm(F,axis=0);r=res-res.mean()
    scores=(F.T@r/np.maximum(s,1e-12))**2
    a,b=group_pairs(k);cross=dict(zip(zip(a,b),scores[k:]))
    def rank(q):
        score=sum(scores[i] for i in q)
        if kind=='joint_moments':score+=sum(cross[min(i,j),max(i,j)] for i,j in itertools.combinations_with_replacement(q,2))
        return -score,len(q),q
    return sorted((q for q in space if q!=initial),key=rank)[:3],int(6*F.size+3*len(space))

def run(seed,A,p,T,P,order,initial,condition,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,1780,('repeat','replacement','joint_only','unrelated').index(condition)]))
    def draw(m):return (rng.random((m,len(P)))<P).astype(float)
    X,V,E=draw(200),draw(100),draw(1800)
    t,req=true_task(X,T,P,order,condition);v,_=true_task(V,T,P,order,condition);truth,_=true_task(E,T,P,order,condition)
    y=t+rng.normal(0,1.5,len(X));vy=v+rng.normal(0,1.5,len(V))
    z,w,e=(X[:n]-p)@A,(V-p)@A,(E-p)@A;y=y[:n]
    space=subset_space(A.shape[1]);mapping=match_groups(A,T)
    rows=[]
    for method in ('joint_moments','marginal_moments','random','train_fit_rank','local','frozen'):
        cache={}
        def get(q):
            if q not in cache:cache[q]=fit_subset(z,y,w,vy,e,q)
            return cache[q]
        cur=get(initial);rank_ops=0;top=[]
        if method in ('train_fit_rank','local','frozen'):
            if method!='frozen':
                # Train-rank search as in CPT002; validation outcomes not used to rank.
                if method=='local':
                    for _ in range(2):
                        pool=[get(q) for q in space if q!=cur.subset and len(set(q)-set(cur.subset))<=1 and len(set(cur.subset)-set(q))<=1]
                        top=sorted(pool,key=lambda f:(f.train_loss,len(f.subset),f.subset))[:3]
                        challenger=pick_smallest(top+[cur])
                        if not guard(cur,challenger):break
                        cur=challenger
                else:
                    top=sorted([get(q) for q in space if q!=initial],key=lambda f:(f.train_loss,len(f.subset),f.subset))[:3]
                    challenger=pick_smallest(top+[cur])
                    if guard(cur,challenger):cur=challenger
        else:
            if method!='random':
                F=design(z,initial);_,_,pred,_,res_ops=fit_arrays(F,y,design(w,initial),vy,F)
                res=y-pred;rank_ops+=res_ops
            else:res=np.zeros(n)
            props,ops=propose(z,res,space,initial,method,np.random.default_rng(np.random.SeedSequence([seed,n,{'repeat':1,'replacement':2,'joint_only':3,'unrelated':4}[condition]])))
            rank_ops+=ops;top=[get(q) for q in props]
            challenger=pick_smallest(top+[cur])
            if guard(cur,challenger):cur=challenger
        pred=cur.test_pred;rep={mapping[i][0] for i in cur.subset if i in mapping and mapping[i][1]>.5}
        rows.append(dict(seed=seed,condition=condition,n_train=n,method=method,iid_excess=float(np.mean((pred-truth)**2)),relative_excess=float(np.mean((pred-truth)**2)/max(np.var(truth),1e-10)),candidate_fits=len(cache),estimated_wake_ops=sum(f.ops for f in cache.values())+rank_ops,
            changed=int(cur.subset!=initial),both_represented=int(set(req)<=rep) if req else None,initial_subset=','.join(map(str,initial)),selected_subset=','.join(map(str,cur.subset)),proposal_subsets=';'.join(','.join(map(str,f.subset)) for f in top)))
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--first',type=int,default=68510);ap.add_argument('--seeds',type=int,default=8);ap.add_argument('--out',type=Path,default=Path('proposal_results'));a=ap.parse_args()
    rows=[]
    for seed in range(a.first,a.first+a.seeds):
        A,p,T,P,order,k,seconds=learn_source(seed)
        rand=np.random.default_rng(np.random.SeedSequence([seed,2291]))
        X,V,E=[(rand.random((m,len(P)))<P).astype(float) for m in (700,250,1200)]
        t,_=true_task(X,T,P,order,'repeat');v,_=true_task(V,T,P,order,'repeat')
        y=t+rand.normal(0,1.5,len(X));vy=v+rand.normal(0,1.5,len(V))
        z,w,e=(X-p)@A,(V-p)@A,(E-p)@A
        init=pick_smallest([fit_subset(z,y,w,vy,e,q) for q in subset_space(k)]).subset
        for c in ('repeat','replacement','joint_only','unrelated'):
            for n in (80,200):rows+=run(seed,A,p,T,P,order,init,c,n)
        write_rows(a.out/'runs.tsv',rows);print(seed,flush=True)
    from collections import defaultdict
    g=defaultdict(list)
    for x in rows:g[x['condition'],x['n_train'],x['method']].append(x)
    means=[]
    for (c,n,m),rr in sorted(g.items()):
        v=dict(condition=c,n_train=n,method=m,n=len(rr))
        for key in ('iid_excess','relative_excess','candidate_fits','estimated_wake_ops','changed','both_represented'):
            vals=[x[key] for x in rr if x[key] is not None];v[key]=float(np.mean(vals)) if vals else None
        means.append(v)
    write_rows(a.out/'means.tsv',means)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,n_train=[80,200],nval=100,noise=1.5,top_k_proposals=3,methods=6,notes="Synthetic source bank and stages as CPT002. Local search may have two rounds. Estimated operation proxy excludes source fit and test diagnostics."),indent=2)+'\n')
if __name__=='__main__':main()
