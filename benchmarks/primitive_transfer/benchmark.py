#!/usr/bin/env python3
"""Generic numerical benchmark: learn reusable overlapping primitives from source responses.
Prediction on a separate, scarce target and intervention contrasts are scored against
known noiseless truth. Hidden generator parameters never enter nonoracle fitting.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ.setdefault(v,'1')
import argparse,csv,json,time,math
from dataclasses import dataclass,field
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import ElasticNet
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from collections import defaultdict

OPS=0
def charge(n):
    global OPS
    OPS+=int(n)

def raw_pairs(d):
    return np.triu_indices(d,1)
def group_pairs(k):
    return np.triu_indices(k,0)
def poly(x,diagonal=False):
    a,b=group_pairs(x.shape[1]) if diagonal else raw_pairs(x.shape[1])
    return np.column_stack((x,x[:,a]*x[:,b]))
def true_formula(x,p,A,b,links,private,bias=0):
    z=(x-p)@A
    f=np.full(len(x),bias)+z@b
    for a,c,w in links:f+=w*z[:,a]*z[:,c]
    for a,c,w in private:
        f+=w*(x[:,a]-p[a]) if a==c else w*(x[:,a]-p[a])*(x[:,c]-p[c])
    return f

@dataclass
class Data:
    source_x:np.ndarray; source_y:np.ndarray
    train_x:np.ndarray; train_y:np.ndarray
    val_x:np.ndarray; val_y:np.ndarray
    test_x:np.ndarray; test_true:np.ndarray
    panel_x:np.ndarray; panel_true:np.ndarray
    true_A:np.ndarray; true_private:list
    p:np.ndarray; seed:int; condition:str; replica:int

def generate(seed,condition,d=48,n=600,source_n=2000,nval=300,ntest=1600,noise=1.5,replica=0):
    """Seed controls input structure, sample designs, source and validation noise;
    replica changes only target train label noise. Target-only private effects
    occur in mixed. In unrelated source abstractions are irrelevant to target.
    """
    assert d>=36 and condition in ('shared','mixed','unrelated')
    r=np.random.default_rng(seed)
    ranks=r.permutation(d);freq=.012+.41/(np.arange(1,d+1)**.8);p=np.empty(d);p[ranks]=freq
    k=6;A=np.zeros((d,k))
    # At least one relatively frequent member per group; other memberships hidden.
    active=ranks[:int(.78*d)];assignment=np.tile(np.arange(k),int(np.ceil(len(active)/k)))[:len(active)]
    for start in range(0,len(active),k):r.shuffle(assignment[start:start+k])
    A[active,assignment]=1
    if condition=='mixed':
        for j in r.choice(active[k:],max(1,len(active)//4),replace=False):
            other=np.flatnonzero(A[j]==0);A[j,r.choice(other)]=1
    B=r.normal(0,1.25,(k,10)); B-=B.mean(1,keepdims=True)
    # Separate source/target observations; all methods may use the same source.
    def draw(m):return (r.random((m,d))<p).astype(float)
    sx=draw(source_n); sy=(sx-p)@A@B+r.normal(0,noise,(source_n,B.shape[1]))
    tx,vx,ex=draw(n),draw(nval),draw(ntest)
    TA=A.copy()
    if condition=='unrelated':
        # Arbitrary target preferences with no shared source membership.
        TA=np.eye(d); b=r.normal(0,1.5,d);b[r.choice(d,d//4,replace=False)]=0
        choices=r.choice(d,12,replace=False)
        links=[(int(a),int(c),float(w)) for a,c,w in zip(choices[:6],choices[6:],r.choice([-1,1],6)*r.uniform(2,4,6))]
    else:
        b=r.choice([-1,1],k)*r.uniform(1.5,3,k)
        links=[(0,1,3.4),(2,3,-3.0),(4,5,2.7),(0,4,-2.0)]
    private=[]
    if condition=='mixed':
        for j in r.choice(active[6:],4,replace=False):
            private.append((int(j),int(j),float(r.choice([-1,1])*r.uniform(2,4))))
        for j in r.choice(active[6:],(2,2),replace=False):
            private.append((int(j[0]),int(j[1]),float(r.choice([-1,1])*r.uniform(4,6))))
    def f(x):return true_formula(x,p,TA,b,links,private)
    dy=f(tx)+np.random.default_rng(np.random.SeedSequence([seed,998,replica])).normal(0,noise,n)
    vy=f(vx)+r.normal(0,noise,nval)
    a,c=raw_pairs(d);panel=np.zeros((1+d+len(a),d));panel[1:1+d]=np.eye(d);panel[1+d+np.arange(len(a)),a]=1;panel[1+d+np.arange(len(a)),c]=1
    return Data(sx,sy,tx,dy,vx,vy,ex,f(ex),panel,f(panel),TA,private,p,seed,condition,replica)

# Raw-coefficient ridge. Standardising nonconstant columns makes common and
# rare columns comparable but may amplify sparse noise; tune alpha on validation.
def ridge_path(F,y,alphas,standard=True):
    n,p=F.shape;dim=min(n,p);q=1 if y.ndim==1 else y.shape[1]
    charge(2*n*p*dim+9*dim**3+2*n*p*q+len(alphas)*(4*dim*dim*q+2*n*p*q))
    m=F.mean(0);ym=y.mean(0);Z=F-m
    s=np.maximum(np.sqrt((Z*Z).mean(0)),1e-8) if standard else np.ones(F.shape[1])
    Z=Z/s
    if Z.shape[1] <= Z.shape[0]:
        G=Z.T@Z;ev,U=eigh(G);h=U.T@(Z.T@(y-ym))
        for a in alphas:
            w=U@(h/(np.maximum(ev,0)+a) if h.ndim==1 else h/(np.maximum(ev,0)+a)[:,None])
            w=w/s if w.ndim==1 else w/s[:,None]
            yield a,ym-m@w,w
    else:
        G=Z@Z.T;ev,U=eigh(G);h=U.T@(y-ym)
        for a in alphas:
            w=Z.T@(U@(h/(np.maximum(ev,0)+a) if h.ndim==1 else h/(np.maximum(ev,0)+a)[:,None]))
            w=w/s if w.ndim==1 else w/s[:,None]
            yield a,ym-m@w,w

def design(x,p,A=None,quadratic=True,private=()):
    z=x-p
    if A is not None:z=z@A
    F=poly(z,A is not None) if quadratic else z
    if len(private):
        raw=poly(x-p)
        F=np.column_stack((F,raw[:,list(private)]))
    return F

@dataclass
class Model:
    p:np.ndarray; A:object; quadratic:bool; private:tuple; intercept:float; coef:np.ndarray
    name:str=''; val:float=math.inf; alpha:float=0.; edit_count:int=0
    time:float=0.; discrete:bool=False; ops:int=0; notes:dict=field(default_factory=dict)
    def predict(self,x):return self.intercept+design(x,self.p,self.A,self.quadratic,self.private)@self.coef
    def complexity(self):
        n=int(np.sum(np.abs(self.coef)>1e-9))+1
        r=0 if self.A is None else int(np.sum(np.abs(self.A)>1e-9))
        # Binary links and continuous values are not equivalent bits; report separately.
        return n,r if self.discrete else 0,r if not self.discrete else 0

def best_ridge(D,p,A=None,quadratic=True,private=(),name='',alphas=(1.,10.,50.,200.,1000.),discrete=False,private_scale=1.,standard=True,raw_private=False):
    F=design(D.train_x,p,A,quadratic,private);V=design(D.val_x,p,A,quadratic,private)
    # Private scale must affect penalisation after standardisation. Apply per-column
    # ridge weight by prestandardising, then scaling private columns, undo on return.
    if private and (private_scale!=1. or raw_private):
        s=np.maximum(F.std(0),1e-8);scale=1/s
        if raw_private:scale[-len(private):]=private_scale
        else:scale[-len(private):]*=private_scale
        path=ridge_path(F*scale,D.train_y,alphas,False)
    else:
        scale=np.ones(F.shape[1]);path=ridge_path(F,D.train_y,alphas,standard)
    best=None
    for a,ic,w in path:
        w=w*scale;loss=float(np.mean((ic+V@w-D.val_y)**2))
        if best is None or loss<best.val:
            best=Model(p,A,quadratic,tuple(private),float(ic),w,name,loss,a,discrete=discrete)
    return best

def best_elastic(D,p,standard=True):
    F=design(D.train_x,p);V=design(D.val_x,p)
    mean=F.mean(0);s=np.maximum(F.std(0),1e-8) if standard else np.ones(F.shape[1]);Z=(F-mean)/s;best=None
    for a in ((.01,.035,.1,.25,.5) if standard else (.001,.005,.02,.08,.2)):
        m=ElasticNet(alpha=a,l1_ratio=.85,max_iter=5000,tol=2e-4).fit(Z,D.train_y)
        charge(4*len(F)*F.shape[1]*int(m.n_iter_));w=m.coef_/s;ic=m.intercept_-mean@w;loss=float(np.mean((ic+V@w-D.val_y)**2))
        if best is None or loss<best.val:
            best=Model(p,None,True,(),float(ic),w,'target_elastic',loss,a,notes={'solver_iterations':int(m.n_iter_),'solver_dual_gap':float(m.dual_gap_)})
    return best

def source_fingerprints(D):
    X,Y=D.source_x,D.source_y;n=len(X)//2
    def f(x,y):return next(ridge_path(x,y,[2.],False))[2]
    b1=f(X[:n],Y[:n]);b2=f(X[n:],Y[n:]);b=f(X,Y)
    reliability=np.maximum(np.sum(b1*b2,axis=1),0)
    w=np.maximum(np.sum((X-X.mean(0))**2,axis=0),1)
    sigma2=np.mean((Y-Y.mean(0)-(X-X.mean(0))@b)**2)
    return b,reliability,w,float(sigma2)

def assignment_options(k,overlap):
    E=np.eye(k);q=[np.zeros(k)]+list(E)
    if overlap:q.extend(E[a]+E[b] for a,b in zip(*raw_pairs(k)))
    return np.array(q)

def learn_groups(D,k,overlap,b,rel,w,sigma2):
    # Replicated effect fingerprints: use stable nonzero anchors, then assign all
    # input columns to zero, one or two learned primitives. Source labels only.
    d,q=b.shape
    order=np.argsort(-rel);eligible=order[:max(k,min(d,int((rel>q*sigma2/np.maximum(w,1)).sum())))]
    if len(eligible)<k:eligible=order[:k]
    km=KMeans(n_clusters=k,n_init=5,random_state=D.seed+k).fit(b[eligible],sample_weight=np.sqrt(w[eligible]));centers=km.cluster_centers_;charge(5*km.n_iter_*len(eligible)*k*q*4)
    opts=assignment_options(k,overlap);pen=.65*q*sigma2/np.maximum(w,1.)
    A=None
    for _ in range(5):
        err=np.sum((b[:,None,:]-opts[None,:,:]@centers)**2,axis=2)+pen[:,None]*opts.sum(1)
        A=opts[np.argmin(err,axis=1)]
        g=A.T@(w[:,None]*A)+.2*np.eye(k)
        centers=np.linalg.solve(g,A.T@(w[:,None]*b)+.2*centers)
    return A

def choose(models):
    return min(models,key=lambda m:(m.val,m.complexity()[0]))
def private_refine(D,m,guarded=False):
    p=m.p;U=poly(D.train_x-p);r=D.train_y-m.predict(D.train_x);U-=U.mean(0)
    denom=np.sqrt(np.maximum(np.sum(U*U,axis=0),1e-9))
    charge(4*U.size);score=np.abs(U.T@r)/denom
    if guarded:
        # Disallow singleton-support private terms; pooled effects can still
        # predict unseen combinations. Weak evidence is not a discovery.
        raw=poly(D.train_x);score[np.count_nonzero(raw,axis=0)<3]=-np.inf
    d=len(p); candidates=[m]
    for size in (4,10):
        idx=tuple(sorted(i for i in set(np.argsort(-score[:d])[:size]) | set(d+np.argsort(-score[d:])[:size]) if np.isfinite(score[i])))
        for scale in (.35,.8):
            candidates.append(best_ridge(D,p,m.A,m.quadratic,idx,'candidate',alphas=(5.,25.,100.),discrete=m.discrete,private_scale=scale,raw_private=guarded))
    best=min(candidates,key=lambda z:z.val+(.006*len(z.private) if guarded else 0.))
    # Avoid modifying the candidate object used in ablations.
    import copy
    best=copy.copy(best);best.edit_count=m.edit_count
    return best

def revise_groups(D,m,maxedits=2):
    """Target-specific, conditional membership rewrite. Rank proposals by training
    residual improvement under exact fixed-head change, then refit & guard on val.
    Rejected edits are remembered within this run. Source grouping stays unchanged.
    """
    if m.A is None or not m.discrete:return m
    import copy
    cur=copy.copy(m);tried=set();d,k=cur.A.shape;opt=assignment_options(k,True)
    for _ in range(maxedits):
        U=D.train_x-cur.p;Z=U@cur.A;pred=cur.predict(D.train_x);r=D.train_y-pred
        lin=cur.coef[:k];Q=np.zeros((k,k));a,b=group_pairs(k)
        Q[a,b]=cur.coef[k:k+len(a)];Q=(Q+Q.T)/2
        grad=lin+2*Z@Q
        proposals=[]
        for j in range(d):
            delta=opt-cur.A[j]
            changes=U[:,j,None]*(grad@delta.T)+(U[:,j,None]**2)*(np.sum((delta@Q)*delta,axis=1))
            charge(2*len(U)*k*len(opt)+6*len(U)*len(opt));gain=2*r@changes-np.sum(changes**2,axis=0)
            for l in np.argsort(-gain)[:2]:
                key=(j,tuple(opt[l]))
                if gain[l]>0 and key not in tried and np.any(delta[l]):proposals.append((float(gain[l]),j,l,key))
        tests=[]
        for _,j,l,key in sorted(proposals,reverse=True)[:5]:
            tried.add(key);A=cur.A.copy();A[j]=opt[l]
            z=best_ridge(D,cur.p,A,name='revision',discrete=True)
            tests.append(z)
        if not tests:break
        z=choose(tests)
        if z.val>=cur.val-.003:break
        z.edit_count=cur.edit_count+1;cur=z
    return cur

def fit_methods(D):
    global OPS
    p=D.train_x.mean(0);out={};allstart=time.perf_counter();work=0
    def record(name,f,prereq=()):
        nonlocal work
        global OPS
        OPS=0;start=time.perf_counter();m=f();duration=time.perf_counter()-start
        m.name=name;m.time=duration+sum(z.time for z in prereq);m.ops=OPS+sum(z.ops for z in prereq);work+=OPS;out[name]=m;return m
    record('target_linear',lambda:best_ridge(D,p,quadratic=False))
    record('target_ridge',lambda:best_ridge(D,p))
    record('target_ridge_raw',lambda:best_ridge(D,p,alphas=(.1,1.,5.,20.,100.,500.),standard=False))
    record('target_elastic',lambda:best_elastic(D,p))
    record('target_elastic_raw',lambda:best_elastic(D,p,False))
    OPS=0;start=time.perf_counter();b,rel,w,sigma2=source_fingerprints(D);U,_,_=np.linalg.svd(b,full_matrices=False)
    source_seconds=time.perf_counter()-start;source_ops=OPS;work+=OPS
    ks=[4,6,8]
    def source_cost(m):m.time+=source_seconds;m.ops+=source_ops;return m
    def continuous():return choose([best_ridge(D,p,U[:,:k]*np.sqrt(len(p))) for k in ks])
    c=source_cost(record('continuous_pool',continuous))
    cp=record('continuous_private',lambda:private_refine(D,c,True),(c,))
    def discrete(overlap):
        return choose([best_ridge(D,p,learn_groups(D,k,overlap,b,rel,w,sigma2),discrete=True) for k in ks])
    h=source_cost(record('hard_pool',lambda:discrete(False)))
    s=source_cost(record('overlap_pool',lambda:discrete(True)))
    pooled=choose([h,s]);pp=record('pool_private',lambda:private_refine(D,pooled),(h,s))
    gp=record('guarded_private',lambda:private_refine(D,pooled,True),(h,s))
    r=record('revised_pool',lambda:revise_groups(D,pooled),(h,s))
    rp=record('revised_private',lambda:private_refine(D,r,True),(r,))
    import copy
    m=copy.copy(choose(list(out.values())));m.notes={'chosen':m.name};m.name='adaptive';m.time=time.perf_counter()-allstart;m.ops=work;out['adaptive']=m
    if D.condition!='unrelated':
        record('structure_oracle',lambda:best_ridge(D,p,D.true_A,discrete=True))
    return out

def contrasts(pred,d):
    a,b=raw_pairs(d);main=pred[1:1+d]-pred[0]
    pair=pred[1+d:]-pred[1+a]-pred[1+b]+pred[0]
    return main,pair

def evaluate(D,m):
    d=len(D.p);truth=D.panel_true;pan=m.predict(D.panel_x);main,pair=contrasts(pan,d);tm,tp=contrasts(truth,d)
    a,b=raw_pairs(d);joint=(D.train_x[:,a]*D.train_x[:,b]).sum(0)
    joint_all=joint+(D.val_x[:,a]*D.val_x[:,b]).sum(0)
    true=np.abs(tp)>1e-6;unseen=(joint==0)&true;unseen_strict=(joint_all==0)&true
    rare=(D.train_x.sum(0)<=np.median(D.train_x.sum(0)))&(np.abs(tm)>1e-6)
    private_idx={tuple(sorted((a,b))) for a,b,w in D.true_private if a!=b}
    pr=np.array([(i,j) in private_idx for i,j in zip(a,b)])
    def mse(x,mask):return float(np.mean(x[mask]**2)) if mask.any() else None
    coef,links,weights=m.complexity()
    predicted_A=getattr(m,'A',None)
    jaccard=None;subspace=None
    if D.condition!='unrelated' and predicted_A is not None:
        # Invariant to each primitive's label, and to rotations for continuous
        # heads. Extra/missing primitives lower the score. Only diagnostic truth.
        def basis(z):
            u,s,v=np.linalg.svd(z,full_matrices=False)
            return u[:,s>max(z.shape)*np.finfo(float).eps*max(s.max(),1.)]
        u,v=basis(D.true_A),basis(predicted_A)
        subspace=float(np.sum((u.T@v)**2)/max(u.shape[1],v.shape[1],1))
        if getattr(m,'discrete',False):
            A=D.true_A>0;B=predicted_A>0
            intersection=A.astype(float).T@B
            union=A.sum(0)[:,None]+B.sum(0)-intersection
            J=intersection/np.maximum(union,1)
            i,j=linear_sum_assignment(-J)
            jaccard=float(J[i,j].sum()/max(A.shape[1],B.shape[1]))
    ratio=np.zeros_like(tp);ratio[true]=pair[true]/tp[true]
    rec=true&(ratio>=.5)&(ratio<=1.5)
    pm={a for a,b,w in D.true_private if a==b}
    pmask=np.array([j in pm for j in range(d)])
    return dict(seed=D.seed,condition=D.condition,replica=D.replica,method=m.name,chosen=m.notes.get('chosen',''),
      iid_excess=float(np.mean((m.predict(D.test_x)-D.test_true)**2)),val_mse=m.val,
      main_mse=float(np.mean((main-tm)**2)),rare_main_mse=mse(main-tm,rare),
      active_pair_mse=mse(pair-tp,true),unseen_pair_mse=mse(pair-tp,unseen),strict_unseen_pair_mse=mse(pair-tp,unseen_strict),
      null_pair_mse=mse(pair,~true),null_pair_above_1=int(np.sum((~true)&(np.abs(pair)>1))),private_pair_mse=mse(pair-tp,pr),private_main_mse=mse(main-tm,pmask),
      active_pair_recovered_fraction=float(rec.sum()/max(true.sum(),1)),strict_unseen_pair_recovered_fraction=float(rec[unseen_strict].mean()) if unseen_strict.any() else None,
      primitive_jaccard=jaccard,subspace_alignment=subspace,solver_iterations=m.notes.get('solver_iterations'),solver_dual_gap=m.notes.get('solver_dual_gap'),
      active_pairs=int(true.sum()),unseen_active_pairs=int(unseen.sum()),strict_unseen_active_pairs=int(unseen_strict.sum()),
      target_coefficients=coef,binary_membership_links=links,continuous_representation_weights=weights,
      total_complexity_proxy=coef+links+weights,edits=m.edit_count,fit_seconds=m.time,estimated_dominant_ops=m.ops,alpha=m.alpha)

def write_rows(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t');w.writeheader();w.writerows(rows)
    tmp.replace(path)

def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r['condition'],r['method'])].append(r)
    out=[]
    for (c,m),v in sorted(groups.items()):
        r=dict(condition=c,method=m,n=len(v))
        for k in v[0]:
            if k in ('condition','method','seed','replica','chosen'):continue
            x=[float(x[k]) for x in v if x.get(k) not in (None,'')]
            r[k]=float(np.mean(x)) if x else None
        out.append(r)
    return out

def pilot(args):
    rows=[];noise_rows=[]
    for seed in range(args.first,args.first+args.seeds):
        for cond in args.conditions.split(','):
            pred={}
            for rep in range(args.replicas):
                D=generate(seed,cond,d=args.d,n=args.n,source_n=args.source_n,nval=args.nval,noise=args.noise,replica=rep)
                model=fit_methods(D)
                rows.extend(evaluate(D,m) for m in model.values())
                pred[rep]={m.name:m.predict(D.test_x) for m in model.values()}
                print(seed,cond,rep,'done',flush=True)
                write_rows(args.out/'runs.tsv',rows)
            if args.replicas>=2:
                for m in pred[0]:
                    a=pred[0][m];b=pred[1][m];t=D.test_true
                    noise_rows.append(dict(seed=seed,condition=cond,method=m,
                        train_label_noise_variance=float(np.mean((a-b)**2)/2),
                        cross_product_bias=float(np.mean((a-t)*(b-t))),
                        mean_risk=float(np.mean((a-t)**2+(b-t)**2)/2)))
                write_rows(args.out/'noise_pairs.tsv',noise_rows)
    write_rows(args.out/'means.tsv',aggregate(rows))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'manifest.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2)+'\n')

def cli():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--first',type=int,default=68101);p.add_argument('--seeds',type=int,default=4)
    p.add_argument('--replicas',type=int,default=2);p.add_argument('--conditions',default='shared,mixed,unrelated')
    p.add_argument('--d',type=int,default=48);p.add_argument('--n',type=int,default=600);p.add_argument('--source-n',type=int,default=2000);p.add_argument('--nval',type=int,default=300);p.add_argument('--noise',type=float,default=1.5);p.add_argument('--out',type=Path,default=Path('pilot_results'))
    pilot(p.parse_args())
if __name__=='__main__':cli()
