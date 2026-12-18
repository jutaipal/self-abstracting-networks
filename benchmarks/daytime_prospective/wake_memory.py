#!/usr/bin/env python3
"""CPT002: prospective learning potential of dormant representations.

Purely numerical source/target transfer. Source-learned primitives are retained
as a dormant bank rather than always executed. All downstream algorithms see
the same new-task samples; only the available representation and proposal rule
vary. Target generator truth is used only for generating/scoring data.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ.setdefault(key,'1')
import argparse,sys,time,itertools,json,csv,math
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'transfer_pilot'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'primitive_transfer'))
from benchmark import generate,source_fingerprints,learn_groups,poly,ridge_path,best_ridge,best_elastic,write_rows

@dataclass
class Fit:
    subset:tuple
    train_loss:float
    val_losses:np.ndarray
    test_pred:np.ndarray
    coefficients:int
    ops:int

def subset_space(k,cap=2):
    return [q for size in range(cap+1) for q in itertools.combinations(range(k),size)]

def design(z,idx):
    if not idx:return np.zeros((len(z),0))
    return poly(z[:,idx],True)

def fit_arrays(F,y,V,vy,T,alpha=4.):
    # Explicit intercept, variance-scale ridge; no truth or test-based selection.
    n,p=F.shape
    if not p:
        ic=y.mean();return float(np.mean((y-ic)**2)),(vy-ic)**2,np.full(len(T),ic),1,3*n+3*len(V)
    m=F.mean(0);ym=y.mean();s=np.maximum(F.std(0),1e-8);Z=(F-m)/s
    coef=np.linalg.solve(Z.T@Z+alpha*np.eye(p), Z.T@(y-ym))/s
    ic=ym-m@coef
    # Approximate dominant fit work, including validation prediction. Test
    # diagnostics and source structure fitting are not charged to wake proposals.
    ops=int(2*n*p*p+2*n*p+2*p**3/3+2*len(V)*p)
    return float(np.mean((y-ic-F@coef)**2)),(vy-ic-V@coef)**2,ic+T@coef,1+p,ops

def fit_subset(Z,y,V,vy,T,q):
    return Fit(q,*fit_arrays(design(Z,q),y,design(V,q),vy,design(T,q)))

def meanloss(f):return float(f.val_losses.mean())

def guard(current,challenger,guarded=True):
    diff=current.val_losses-challenger.val_losses
    se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
    return bool(diff.mean()>max(.003,se if guarded else 0.))

def pick_smallest(fits):
    """One-SE simplicity choice relative to minimum validation loss."""
    best=min(fits,key=lambda f:meanloss(f))
    elig=[]
    for f in fits:
        diff=f.val_losses-best.val_losses
        if diff.mean()<=diff.std(ddof=1)/np.sqrt(len(diff)):
            elig.append(f)
    return min(elig,key=lambda f:(len(f.subset),meanloss(f),f.subset))

def learn_source(seed):
    # Existing numerical source generator; source labels only in this function's
    # representation selection. The latent A returned separately is diagnostic truth.
    D=generate(seed,'shared',d=48,n=100,source_n=2400,nval=100,noise=1.5)
    cut=1900
    src=SimpleNamespace(source_x=D.source_x[:cut],source_y=D.source_y[:cut],seed=seed)
    start=time.perf_counter()
    b,rel,w,var=source_fingerprints(src);p=src.source_x.mean(0);candidates=[]
    for k in (4,6,8):
        A=learn_groups(src,k,False,b,rel,w,var)
        Z=(src.source_x-p)@A;V=(D.source_x[cut:]-p)@A
        _,ic,co=next(ridge_path(Z,src.source_y,[2.],False))
        val=float(np.mean((D.source_y[cut:]-(ic+V@co))**2))
        candidates.append((val+.002*k,A,k))
    _,A,k=min(candidates,key=lambda z:z[0])
    r=np.random.default_rng(np.random.SeedSequence([seed,8321]))
    order=r.permutation(D.true_A.shape[1])
    true_A=D.true_A;true_p=D.p
    return A,p,true_A,true_p,order,k,time.perf_counter()-start

def true_task(x,true_A,true_p,order,condition):
    z=(x-true_p)@true_A
    a,b,c,d,e,f=order
    if condition=='repeat':return 2.4*z[:,a]-2.1*z[:,b]+4.0*z[:,a]*z[:,b],(a,b)
    if condition=='replacement':return 2.4*z[:,c]-2.1*z[:,d]+4.0*z[:,c]*z[:,d],(c,d)
    if condition=='joint_only':return 10.0*z[:,e]*z[:,f],(e,f)
    if condition=='unrelated':
        # Independent raw-feature effects; no reusable group rule is guaranteed.
        raw=np.argsort(true_p)
        i,j=raw[len(raw)//3],raw[len(raw)//2]
        return 4.5*(x[:,i]-true_p[i])-3.5*(x[:,j]-true_p[j]),()
    raise ValueError(condition)

def match_groups(A,T):
    inter=A.T@T;union=A.sum(0)[:,None]+T.sum(0)-inter
    jac=inter/np.maximum(union,1)
    i,j=linear_sum_assignment(-jac)
    return {x:(int(z),float(jac[x,z])) for x,z in zip(i,j)}

def stage2_select(fits,initial,kind):
    """Cost is number of independently required candidate fits, caching within
    a method. Local move can add/remove/replace one group; coordinated move
    can replace both. Only TRAIN loss ranks proposals. Validation guard sees
    top 3 of each proposal round, not unrestricted candidate outcomes.
    """
    cur=fits[initial];seen={initial};edits=0
    if kind=='frozen':return cur,seen,edits
    if kind=='exhaustive':
        cur=pick_smallest(list(fits.values()));return cur,set(fits),int(cur.subset!=initial)
    local=kind=='local'
    for _ in range(2 if local else 1):
        pool=[]
        for q,f in fits.items():
            if q==cur.subset:continue
            if local and (len(set(q)-set(cur.subset))>1 or len(set(cur.subset)-set(q))>1):continue
            pool.append(f);seen.add(q)
        if not pool:break
        top=sorted(pool,key=lambda f:(f.train_loss,len(f.subset),f.subset))[:3]
        candidate=pick_smallest(top+[cur])
        if candidate.subset==cur.subset or not guard(cur,candidate,kind!='jump_unguarded'):break
        cur=candidate;edits+=1
    return cur,seen,edits

def test_stage2(A,p,true_A,true_p,order,initial,seed,condition,n,noise,source_seconds):
    rnd=np.random.default_rng(np.random.SeedSequence([seed,1780,('repeat','replacement','joint_only','unrelated').index(condition)]))
    def draw(m):return (rnd.random((m,len(p)))<true_p).astype(float)
    # Nested learning curves across n: independent held-out fixed validation and test panels.
    Xfull=draw(200);V=draw(100);T=draw(1800)
    f,req=true_task(Xfull,true_A,true_p,order,condition)
    vf,_=true_task(V,true_A,true_p,order,condition);tf,_=true_task(T,true_A,true_p,order,condition)
    yfull=f+rnd.normal(0,noise,len(Xfull));vy=vf+rnd.normal(0,noise,len(V))
    X,y=Xfull[:n],yfull[:n]
    Z,ZZ,TT=(X-p)@A,(V-p)@A,(T-p)@A
    allsub=subset_space(A.shape[1]);fits={q:fit_subset(Z,y,ZZ,vy,TT,q) for q in allsub}
    mapping=match_groups(A,true_A);rows=[]
    banklinks=int(np.count_nonzero(A));truthvar=float(np.var(tf))
    def emit(name,f,seen,edits=0,memory=True,raw=False):
        if raw:
            active_links=0;bank=0;recovered=None;new=None
        else:
            active_links=int(np.count_nonzero(A[:,f.subset])) if f.subset else 0
            bank=banklinks-active_links if memory else 0
            represented={mapping[i][0] for i in f.subset if i in mapping and mapping[i][1]>.5}
            recovered=len(set(req)&represented) if req else None;new=len(set(f.subset)-set(initial))
        cost=sum(fits[q].ops for q in seen) if seen is not None else f.ops
        rows.append(dict(seed=seed,condition=condition,n_train=n,noise=noise,method=name,
            iid_excess=float(np.mean((f.test_pred-tf)**2)),relative_excess=float(np.mean((f.test_pred-tf)**2)/max(truthvar,1e-10)),
            val_mse=meanloss(f),stage1_active_groups=len(initial),bank_groups=A.shape[1],
            active_groups=len(f.subset) if not raw else None,target_coefficients=f.coefficients,
            active_links=active_links,dormant_links=bank,total_repr_proxy=f.coefficients+active_links+bank,
            newly_activated_groups=new,required_groups=len(req),required_groups_represented=recovered,
            edits=edits,candidate_fits=len(seen) if seen is not None else None,estimated_wake_ops=cost,
            source_seconds=source_seconds,initial_subset=','.join(map(str,initial)),selected_subset=','.join(map(str,f.subset))))
    for kind in ('frozen','local','jump','jump_unguarded','exhaustive'):
        f,seen,edits=stage2_select(fits,initial,kind)
        emit(kind,f,seen,edits,memory=kind!='frozen')
    # Fixed static access to all source primitives; tuned ridge alpha on wake val.
    q=tuple(range(A.shape[1]));cands=[Fit(q,*fit_arrays(design(Z,q),y,design(ZZ,q),vy,design(TT,q),alpha)) for alpha in (1.,4.,20.,100.)]
    dense=min(cands,key=meanloss);dense.ops=sum(f.ops for f in cands);emit('dense_bank',dense,None)
    # Strong target-only raw ridge and elastic net, both validation tuned.
    D=SimpleNamespace(train_x=X,train_y=y,val_x=V,val_y=vy)
    for method,learner in [('raw_ridge',lambda:best_ridge(D,X.mean(0),alphas=(.1,1.,5.,20.,100.,500.),standard=False)),
                           ('raw_elastic',lambda:best_elastic(D,X.mean(0),False))]:
        import benchmark
        benchmark.OPS=0
        m=learner()
        f=Fit((),0.,(m.predict(V)-vy)**2,m.predict(T),m.complexity()[0],benchmark.OPS)
        emit(method,f,None,memory=False,raw=True)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--first',type=int,default=68501);p.add_argument('--seeds',type=int,default=8);p.add_argument('--out',type=Path,default=Path('wake_results'));a=p.parse_args()
    rows=[];initial_rows=[]
    for seed in range(a.first,a.first+a.seeds):
        A,popmean,T,P,order,k,seconds=learn_source(seed)
        rand=np.random.default_rng(np.random.SeedSequence([seed,2291]))
        def draw(m):return (rand.random((m,len(P)))<P).astype(float)
        X,V,E=draw(700),draw(250),draw(1200)
        t,_=true_task(X,T,P,order,'repeat');v,_=true_task(V,T,P,order,'repeat');truth,_=true_task(E,T,P,order,'repeat')
        y=t+rand.normal(0,1.5,len(X));vy=v+rand.normal(0,1.5,len(V))
        z,w,q=(X-popmean)@A,(V-popmean)@A,(E-popmean)@A
        fs=[fit_subset(z,y,w,vy,q,s) for s in subset_space(k)]
        f=pick_smallest(fs);initial=f.subset
        initial_rows.append(dict(seed=seed,k=k,initial_subset=','.join(map(str,initial)),stage1_risk=float(np.mean((truth-f.test_pred)**2)),stage1_active_links=int(np.count_nonzero(A[:,initial])),bank_links=int(np.count_nonzero(A))))
        for condition in ('repeat','replacement','joint_only','unrelated'):
            for n in (80,200):
                rows.extend(test_stage2(A,popmean,T,P,order,initial,seed,condition,n,1.5,seconds))
        write_rows(a.out/'runs.tsv',rows);write_rows(a.out/'initial.tsv',initial_rows)
        print(seed,'stage1',initial,'completed',flush=True)
    from collections import defaultdict
    g=defaultdict(list)
    for r in rows:g[r['condition'],r['n_train'],r['method']].append(r)
    out=[]
    for (c,n,m),v in sorted(g.items()):
        z=dict(condition=c,n_train=n,method=m,n=len(v))
        for key in ('iid_excess','relative_excess','val_mse','target_coefficients','active_links','dormant_links','total_repr_proxy','newly_activated_groups','required_groups_represented','edits','candidate_fits','estimated_wake_ops'):
            values=[x[key] for x in v if x[key] is not None];z[key]=float(np.mean(values)) if values else None
        out.append(z)
    write_rows(a.out/'means.tsv',out)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,n_train=[80,200],nval=100,noise=1.5,conditions=['repeat','replacement','joint_only','unrelated'],source_n=2400,stage1_n=700,cap=2,method_count=8),indent=2)+'\n')
if __name__=='__main__':main()
