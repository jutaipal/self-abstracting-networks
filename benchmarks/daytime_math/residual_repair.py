#!/usr/bin/env python3
"""CPT007: finite-difference scores for structural repair; numerical matrices."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'daytime_followup'))
from repair_abstraction import *
from collections import defaultdict
import time

METHODS=('fixed','random','finite_gain','projected','full_rank','raw_residual','hybrid','original')
CASES=('clean','one_swap','two_swaps','private')
SIZES=(160,400)
TOP=3

def quad(z):
    return poly(z,True)

def ridge_coeff(F,y,reference):
    """Return unscaled polynomial coefficients and intercept."""
    m=F.mean(0);ym=y.mean()
    s=np.maximum(np.maximum(F.std(0),reference.std(0)),1e-8)
    Z=(F-m)/s
    c=np.linalg.solve(Z.T@Z+4*np.eye(F.shape[1]),Z.T@(y-ym))/s
    return ym-m@c,c

def linear_quadratic(c,k):
    b=c[:k];a,d=np.triu_indices(k)
    Q=np.zeros((k,k))
    Q[a,d]=c[k:]*np.where(a==d,1.,.5)
    Q[d,a]=Q[a,d]
    return b,Q

def exact_change(z,delta,b,Q):
    """f(z+delta)-f(z) for a quadratic f; rows of delta may differ."""
    return np.sum(delta*(b+2*z@Q),axis=1)+np.sum((delta@Q)*delta,axis=1)

def moments(z,x,r,b,Q,j,B,mode):
    """Rank candidate swaps without fitting new quadratic models.
    x is centered raw matrix. Gain is exact for fixed coefficients.
    Projected is exact for *adding* a column to an OLS fit, not replacing it.
    """
    remove,add=np.meshgrid(np.flatnonzero(B[:,j]),np.flatnonzero(B[:,j]==0),indexing='ij')
    remove=remove.ravel();add=add.ravel()
    delta=x[:,add]-x[:,remove]
    d=delta*(b[j]+2*z@Q[:,j])[:,None]+Q[j,j]*delta**2
    if mode=='finite_gain':
        score=2*(r@d)-np.sum(d*d,axis=0)
    elif mode=='projected':
        H=np.column_stack((np.ones(len(z)),quad(z)))
        U,s,_=np.linalg.svd(H,full_matrices=False);U=U[:,s>1e-8]
        w=d-U@(U.T@d);rr=r-U@(U.T@r)
        score=(rr@w)**2/np.maximum(np.sum(w*w,axis=0),1e-10)
    else:raise ValueError(mode)
    # Count dominant matrix arithmetic only, excludes sorting and designs.
    ops=int((12 if mode=='finite_gain' else 12+4*(1+quad(z).shape[1]))*d.size)
    return remove,add,score,ops

def kernel_predict(Z,y,T,R):
    """Fixed Gaussian kernel ridge for a distinct non-polynomial target."""
    scale=np.maximum(R.std(0),.15)
    Z=Z/scale;T=T/scale
    def K(a,b):
        d=np.maximum(np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*a@b.T,0)
        return np.exp(-d/(2*a.shape[1]))
    ym=y.mean()
    coef=np.linalg.solve(K(Z,Z)+.25*np.eye(len(Z)),y-ym)
    return ym+K(T,Z)@coef

def check_algebra():
    rng=np.random.default_rng(91)
    z=rng.normal(size=(70,3));delta=rng.normal(size=z.shape);c=rng.normal(size=quad(z).shape[1])
    b,Q=linear_quadratic(c,3)
    direct=(quad(z+delta)-quad(z))@c
    assert np.allclose(direct,exact_change(z,delta,b,Q),atol=1e-10)
    j=1;d=delta[:,j]
    direct=(quad(z+delta*np.eye(3)[j])-quad(z))@c
    assert np.allclose(direct,d*(b[j]+2*z@Q[:,j])+Q[j,j]*d*d,atol=1e-10)
    # Projection identity for adding one predictor to an *unregularized* model.
    H=np.column_stack((np.ones(len(z)),quad(z)));a=rng.normal(size=len(z));y=rng.normal(size=len(z))
    U,s,_=np.linalg.svd(H,full_matrices=False);U=U[:,s>1e-10]
    r=y-U@(U.T@y);w=a-U@(U.T@a)
    e=y-np.column_stack((H,a))@np.linalg.lstsq(np.column_stack((H,a)),y,rcond=None)[0]
    assert np.allclose(r@r-e@e,(r@w)**2/(w@w),atol=1e-10)

def run(seed,A,p,T,P,order,k):
    original,R=choose_initial(seed,A,p,T,P,order,k)
    if original.shape[1]!=2:
        raise ValueError(f'seed {seed} initial representation has {original.shape[1]} groups')
    rng=np.random.default_rng(np.random.SeedSequence([seed,7219]))
    X,V,E,U,UE=[(rng.random((n,len(P)))<P).astype(float) for n in (400,200,1600,80,1600)]
    f,_=true_task(X,T,P,order,'repeat');vf,_=true_task(V,T,P,order,'repeat');truth0,_=true_task(E,T,P,order,'repeat')
    noise=rng.normal(0,1.5,len(X));vnoise=rng.normal(0,1.5,len(V))
    def next_task(x):
        z=(x-P)@T;a,b=order[:2]
        return -1.8*z[:,a]+3.2*z[:,b]-3.0*z[:,a]*z[:,b]+1.4*z[:,a]**2
    def nonpoly(x):
        z=(x-P)@T;a,b=order[:2]
        return 3*np.tanh(1.8*z[:,a])*np.cos(1.3*z[:,b])+1.4*np.sin(2*z[:,b])
    next_y=next_task(U)+rng.normal(0,1.5,len(U));next_truth=next_task(UE)
    np_y=nonpoly(U)+rng.normal(0,1.,len(U));np_truth=nonpoly(UE)
    # Both earlier and reference observations are allowed to estimate scale.
    xall,v,e,u,ue,ref=[a-p for a in (X,V,E,U,UE,R)]
    def design_raw(x,B,raw=()):
        z=x@B
        return np.column_stack((z,x[:,raw])) if raw else z
    def F(x,B,raw=()):return quad(design_raw(x,B,raw))
    def train_fit(x,y,B,raw=()):
        f=F(x,B,raw);rf=F(ref,B,raw);ic,c=ridge_coeff(f,y,rf)
        pred=ic+f@c
        return float(np.mean((y-pred)**2)),pred,ic,c
    def test_fit(x,y,B,raw=(),V=v,vy=None,T=e):
        return fit_reference(F(x,B,raw),y,F(V,B,raw),vy,F(T,B,raw),F(ref,B,raw))
    def swap(B,j,a,b):
        C=B.copy();C[int(a),j]=0;C[int(b),j]=1
        return C
    rows=[]
    for condition in CASES:
        crng=np.random.default_rng(np.random.SeedSequence([seed,1223,CASES.index(condition)]))
        damaged=original.copy();swaps=1 if condition=='one_swap' else 2 if condition=='two_swaps' else 0
        for j in range(2):
            rem=crng.choice(np.flatnonzero(damaged[:,j]),swaps,replace=False)
            add=crng.choice(np.flatnonzero(damaged[:,j]==0),swaps,replace=False)
            damaged[rem,j]=0;damaged[add,j]=1
        # Private raw effects unrelated to the original two groups, current target only.
        # Choose features from those outside the two existing true groups, explicitly a generator choice.
        other=np.flatnonzero(T[:,order[:2]].sum(1)==0)
        private=crng.choice(other,2,replace=False)
        def private_value(x):
            q=x-P
            return 2.5*q[:,private[0]]-2.0*q[:,private[1]]+2.0*q[:,private[0]]*q[:,private[1]]
        yfull=f+noise;vy=vf+vnoise;truth=truth0
        if condition=='private':yfull=yfull+private_value(X);vy=vy+private_value(V);truth=truth+private_value(E)
        for n in SIZES:
            x=xall[:n];y=yfull[:n]
            for method in METHODS:
                B=damaged.copy();raw=();fits=0;rankops=0;edits=0;start=time.perf_counter()
                if method=='original':B=original.copy()
                elif method not in ('fixed',):
                    for rd in range(2):
                        sl=slice(rd*100,(rd+1)*100)
                        base=train_fit(x,y,B,raw);fits+=1
                        # Once a raw correction is activated it is retained: deliberate simple hybrid.
                        R0=y-base[1];z=x@B
                        pool=[]
                        if method!='raw_residual' and not raw:
                            tops=[]
                            b,Q=linear_quadratic(base[3],2)
                            for j in range(2):
                                a,d=np.meshgrid(np.flatnonzero(B[:,j]),np.flatnonzero(B[:,j]==0),indexing='ij')
                                a=a.ravel();d=d.ravel()
                                if method=='full_rank':
                                    score=np.array([-train_fit(x,y,swap(B,j,i,h))[0] for i,h in zip(a,d)])
                                    fits+=len(score)
                                elif method=='random':
                                    prng=np.random.default_rng(np.random.SeedSequence([seed,CASES.index(condition),n,rd,j]))
                                    score=prng.random(len(a))
                                else:
                                    kind='finite_gain' if method=='hybrid' else method
                                    a,d,score,ops=moments(z,x,R0,b,Q,j,B,kind);rankops+=ops
                                top=np.argsort(-score,kind='stable')[:TOP]
                                tops.append([swap(B,j,a[i],d[i]) for i in top])
                            candidates=tops[0]+tops[1]
                            for C,D in itertools.product(*tops):
                                Q2=B.copy();Q2[:,0]=C[:,0];Q2[:,1]=D[:,1];candidates.append(Q2)
                            local=[]
                            for C in candidates:
                                local.append((train_fit(x,y,C)[0],C,()))
                                fits+=1
                            pool.append(min(local,key=lambda q:q[0]))
                        if method in ('raw_residual','hybrid') and not raw:
                            scores=rank_residual_local(x,F(x,B),R0)
                            # Equal candidate count for screen variants; one raw candidate.
                            r=tuple(sorted(np.argsort(-scores)[:2]))
                            pool.append((train_fit(x,y,B,r)[0],B.copy(),r));fits+=1
                            rankops+=int(4*x.size*(1+F(x,B).shape[1]))
                        if not pool:break
                        cur=test_fit(x,y,B,raw,V=v[sl],vy=vy[sl],T=e[:0]);fits+=1
                        contenders=[]
                        for _,C,rc in pool:
                            cand=test_fit(x,y,C,rc,V=v[sl],vy=vy[sl],T=e[:0]);fits+=1
                            diff=cur[1]-cand[1];se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
                            if diff.mean()>max(.003,se):
                                contenders.append((cand[1],C,rc))
                        if not contenders:break
                        # Prefer structurally simpler candidate if one-SE from apparent best.
                        best=min(contenders,key=lambda c:np.mean(c[0]))
                        eligible=[c for c in contenders if np.mean(c[0]-best[0])<=np.std(c[0]-best[0],ddof=1)/np.sqrt(len(best[0]))]
                        _,C,rc=min(eligible,key=lambda c:(len(c[2]),np.mean(c[0])))
                        edits+=int(np.sum(np.any(C!=B,axis=0)))+int(rc!=raw);B=C;raw=rc
                seconds=time.perf_counter()-start
                m=test_fit(x,y,B,raw,vy=vy)
                t=test_fit(u,next_y,B,raw,V=ue[:0],vy=np.empty(0),T=ue)
                # New non-polynomial regressor, identical feature-count-dependent
                # kernel rule; no current-task coefficients are reused.
                pred=kernel_predict(design_raw(u,B,raw),np_y,design_raw(ue,B,raw),design_raw(ref,B,raw))
                match=match_groups(B,T);jac=float(np.mean([match[j][1] for j in range(2)]))
                rows.append(dict(seed=seed,condition=condition,n_train=n,method=method,iid_excess=float(np.mean((m[2]-truth)**2)),
                    future80_excess=float(np.mean((t[2]-next_truth)**2)),future_nonlinear80=float(np.mean((pred-np_truth)**2)),
                    group_jaccard=jac,links_from_original=int(np.count_nonzero(B!=original)),exact_restore=int(np.array_equal(B,original)),
                    active_links=int(np.count_nonzero(B))+len(raw),coefficients=m[3],raw_terms=len(raw),edits=edits,
                    candidate_fits=fits+1,estimated_screen_ops=rankops,proposal_seconds=seconds))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--first',type=int,default=68902);p.add_argument('--seeds',type=int,default=8);p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args()
    check_algebra();rows=[];skipped=[]
    for seed in range(a.first,a.first+a.seeds):
        A,pop,T,P,order,k,sec=learn_source(seed)
        try:rows+=run(seed,A,pop,T,P,order,k)
        except ValueError as err:skipped.append(str(err));print(err,flush=True);continue
        write_rows(a.out/'runs.tsv',rows);print(seed,flush=True)
    g=defaultdict(list)
    for r in rows:g[r['condition'],r['n_train'],r['method']].append(r)
    means=[]
    for (c,n,m),rr in sorted(g.items()):
        r=dict(condition=c,n_train=n,method=m,n=len(rr))
        for key in ('iid_excess','future80_excess','future_nonlinear80','group_jaccard','links_from_original','exact_restore','active_links','coefficients','raw_terms','edits','candidate_fits','estimated_screen_ops','proposal_seconds'):
            r[key]=float(np.mean([q[key] for q in rr]))
        means.append(r)
    write_rows(a.out/'means.tsv',means)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,conditions=CASES,methods=METHODS,n_train=SIZES,nval=200,rounds=2,proposals_per_group=TOP,noise=1.5,future_train=80,nonlinear_noise=1.,skipped=skipped),indent=2)+'\n')
if __name__=='__main__':main()
