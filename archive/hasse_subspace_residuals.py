import numpy as np, itertools as it, csv
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split
from functools import lru_cache

# All methods use the same dictionary and penalty; no per-observation neurons.
def design(b,c=None):
    p=b.shape[1]; sets=[s for k in (1,2,3) for s in it.combinations(range(p),k)]
    x=np.column_stack([np.prod(b[:,s],axis=1) for s in sets]+([] if c is None else [c[:,i] for i in range(p)]))
    idx={s:i for i,s in enumerate(sets)}
    blocks=[tuple(idx[t] for k in range(1,len(s)+1) for t in it.combinations(s,k)) for s in sets if len(s)>1]
    return x,blocks,sets

def run(x,xt,y,yt,blocks,lam,seed):
    rng=np.random.default_rng(seed); xm=x.mean(0); xs=x.std(0); xs[xs<1e-8]=1
    x=(x-xm)/xs; xt=(xt-xm)/xs; ym=y.mean(); ys=y.std(); y=(y-ym)/ys
    n,p=x.shape; G=x.T@x/n; h=x.T@y/n; yy=y@y/n
    @lru_cache(None)
    def fit(s):
        if not s:return yy,np.empty(0)
        ii=np.array(s); a=G[np.ix_(ii,ii)]; v=h[ii]
        w=np.linalg.solve(a+1e-9*np.eye(len(ii)),v)
        return yy-2*w@v+w@a@w+lam*len(s),w
    def local(s):
        s=tuple(sorted(set(s)))
        for _ in range(35):
            v,w=fit(s); ii=np.array(s,dtype=int)
            if s:
                g=G[np.ix_(ii,ii)]; inv=np.linalg.pinv(g,rcond=1e-9); resid=h-G[:,ii]@w
                den=np.diag(G)-np.sum((G[:,ii]@inv)*G[:,ii],axis=1)
            else:resid=h.copy();den=np.diag(G).copy()
            gain=np.divide(resid**2,den,out=np.zeros(p),where=den>1e-8);gain[ii]=-np.inf
            j=int(np.argmax(gain)); cand=tuple(sorted(s+(j,))) if j not in s else s
            best=min([cand]+[s[:k]+s[k+1:] for k in range(len(s))]+[s],key=lambda t:fit(t)[0])
            if fit(best)[0]>=v-1e-10:break
            s=best
        return s
    base=local(()); out={'local':base}
    # Match block sizes and number of proposals. All block proposals receive full local refitting.
    picks=rng.integers(len(blocks),size=30); chosen=[blocks[i] for i in picks]
    random=[tuple(rng.choice(p,len(b),replace=False)) for b in chosen]
    for name,bs in [('hasse_blocks',chosen),('random_blocks',random)]:
        best=base
        for k,b in enumerate(bs):
            # alternate additive jump and replacement jump
            start=tuple(set(best).union(b)) if k%2==0 else b
            t=local(start)
            if fit(t)[0]<fit(best)[0]-1e-10:best=t
        out[name]=best
    # Lasso path, select support by same penalized refitted training loss.
    best=()
    for a in np.geomspace(.008,.5,20):
        model=Lasso(alpha=a,fit_intercept=False,max_iter=4000).fit(x,y)
        s=tuple(np.flatnonzero(abs(model.coef_)>1e-6));
        if fit(s)[0]<fit(best)[0]:best=s
    out['lasso_refit']=best
    rows=[]
    for name,s in out.items():
        loss,w=fit(s); pred=ym+ys*(xt[:,s]@w if s else np.zeros(len(xt)))
        rows.append((name,len(s),loss,float(np.sqrt(np.mean((pred-yt)**2))),','.join(map(str,s))))
    return rows

def main():
    results=[]
    for seed in range(12):
        rng=np.random.default_rng(seed); b=rng.integers(0,2,(180,8)); bt=np.array(list(it.product((0,1),repeat=8))); seen=set(map(tuple,b)); bt=np.array([v for v in bt if tuple(v) not in seen])
        def truth(b):
            # Two general rules, an interaction only visible jointly, and two lower-level residuals.
            return 1.5*b[:,0]-1.2*b[:,1]+1.8*(2*b[:,2]-1)*(2*b[:,3]-1)+2.0*np.prod(b[:,[0,4,5]],1)-1.5*np.prod(b[:,[1,6,7]],1)
        x,blocks,sets=design(b);xt,_,_=design(bt)
        for noise in (.3,1.0):
            y=truth(b)+rng.normal(0,noise,len(b)); yt=truth(bt)
            for name,k,loss,rmse,s in run(x,xt,y,yt,blocks,.009 if noise==.3 else .018,seed):
                results.append(('synthetic',noise,seed,name,k,loss,rmse,s))
        d=load_diabetes(); a,at,y,yt=train_test_split(d.data,d.target,test_size=.3,random_state=seed); med=np.median(a,0)
        x,blocks,_=design(a>med,a);xt,_,_=design(at>med,at)
        for name,k,loss,rmse,s in run(x,xt,y,yt,blocks,.015,seed):results.append(('diabetes',0,seed,name,k,loss,rmse,s))
    with open('/mnt/data/hasse_subspace_residuals.tsv','w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['dataset','noise','seed','method','features','objective','test_rmse','support']);w.writerows(results)
    for d,noise in [('synthetic',.3),('synthetic',1.),('diabetes',0)]:
        for m in ['local','hasse_blocks','random_blocks','lasso_refit']:
            r=[x for x in results if x[:2]==(d,noise) and x[3]==m];print(d,noise,m,len(r),np.mean([x[4:7] for x in r],axis=0))
if __name__=='__main__':main()
