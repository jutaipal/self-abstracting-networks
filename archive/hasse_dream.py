import numpy as np, csv, argparse
from functools import lru_cache

def merges(p):
    for a in range(max(p)+1):
        for b in range(a+1,max(p)+1):
            q=[a if x==b else x for x in p]; d={}; yield tuple(d.setdefault(x,len(d)) for x in q)

def run(seed,noise,width):
    rng=np.random.default_rng(seed); n=8
    a=rng.permutation(np.repeat([0,1,2],[3,3,2])); b=rng.permutation(np.repeat([0,1,2],[3,3,2])); truth=rng.normal(size=(3,3))[a[:,None],b]
    idx=rng.permutation(n*n); obs=idx[:48]; test=idx[48:]; i,j=np.unravel_index(obs,(n,n)); y=truth.ravel()[obs]+rng.normal(0,noise,len(obs)); start=(tuple(range(n)),)*2
    # Gaussian residual code plus fixed precision block values and assignment code proxy.
    @lru_cache(None)
    def fit(p,q):
        p=np.array(p); q=np.array(q); k=p.max()+1; l=q.max()+1; z=p[i]*l+q[j]; count=np.bincount(z,minlength=k*l); sums=np.bincount(z,weights=y,minlength=k*l); means=np.divide(sums,count,out=np.full(k*l,y.mean()),where=count>0); pred=means[(p[:,None]*l+q).ravel()]; sse=np.sum((pred[obs]-y)**2); cost= k*l*8+n*(np.log2(k)+np.log2(l)); score=sse/(2*max(noise,.05)**2*np.log(2))+cost; return score,cost,pred
    beam=[start]; best=start; path=[]; parent={};
    for depth in range(1,2*(n-1)+1):
        candidates={}
        for p,q in beam:
            for s in [(r,q) for r in merges(p)]+[(p,r) for r in merges(q)]:
                candidates.setdefault(s,(p,q))
        if not candidates: break
        beam=sorted(candidates,key=lambda s:fit(*s)[0])[:width]
        for s in beam: parent[s]=candidates[s]
        if fit(*beam[0])[0]<fit(*best)[0]: best=beam[0]
        if width==1 and fit(*beam[0])[0]>fit(*candidates[beam[0]])[0]: break
    s=best
    while s!=start:
        path.append(s); s=parent[s]
    path=[start]+path[::-1]; score,cost,pred=fit(*best)
    exact=lambda p,a: np.array_equal(np.equal.outer(p,p),np.equal.outer(a,a))
    return dict(seed=seed,noise=noise,width=width,blocks=(max(best[0])+1)*(max(best[1])+1),bits=cost,rmse=np.sqrt(np.mean((pred[test]-truth.ravel()[test])**2)),memory_rmse=np.sqrt(np.mean((y.mean()-truth.ravel()[test])**2)),exact=int(exact(best[0],a) and exact(best[1],b)),evaluated=fit.cache_info().currsize,path=';'.join(f'{max(p)+1}x{max(q)+1}' for p,q in path))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=10); args=ap.parse_args(); rows=[run(s,n,w) for n in [0,.1,.3] for s in range(args.seeds) for w in [1,12]]
    with open('/mnt/data/hasse_results.tsv','w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t');wr.writeheader();wr.writerows(rows)
    for n in [0,.1,.3]:
        for w in [1,12]:
            r=[x for x in rows if x['noise']==n and x['width']==w];print(n,w,{k:round(np.mean([x[k] for x in r]),4) for k in ['blocks','bits','rmse','memory_rmse','exact','evaluated']})
