#!/usr/bin/env python3
"""PT002: fixed-effect normal means across five related numerical tasks.

Explicit comparison of finite-task hierarchical sharing, variance-evidence
pooling, and estimation of an independent replicate noise scale. No biological
data, sequence encoders, real competition training or metric tuning.
"""
from rank_geometry import *
from collections import defaultdict
T=5;D=96;BS=8
METHODS=('local','complete_pool','global_eb','coordinate_eb','block_eb','random_block_eb','validation_global','known_covariance','known_mean')
CASES=('structured','scrambled','task_clusters')
SIZES=(50,200,800)

def groups_for(seed,rng,condition):
    group=np.repeat(np.arange(D//BS),BS)
    tau_block=np.tile([0.,.1,.35,.8],D//BS//4)
    tau=tau_block[group]
    # The block strata are observable in this toy problem, not the variance
    # values. The deliberately scrambled control breaks the relationship.
    if condition=='scrambled':tau=tau[rng.permutation(D)]
    # Correlation structure of task deviations; diagonal one.
    A=np.eye(T)
    if condition=='task_clusters':
        A=np.array([[1,.8,-.3,-.3,0],[.8,1,-.3,-.3,0],[-.3,-.3,1,.8,0],[-.3,-.3,.8,1,0],[0,0,0,0,1.]])
    return group,tau,A

def other_mean(x):
    return (x.sum(0,keepdims=True)-x)/(T-1)

def pooling(x,s2,tau2,cov=None):
    # x is mean of two independent estimates; tau2 may be scalar/vector.
    # Reference is leave-one-task-out, finite reference uncertainty included.
    tau2=np.broadcast_to(tau2,(x.shape[1],))
    v=(s2.sum(0,keepdims=True)-s2)/(T-1)**2
    if cov is None:
        aa=tau2[None,:]*(1+1/(T-1))+v
    else:
        A=np.eye(T)-(np.ones((T,T))-np.eye(T))/(T-1)
        aa=np.einsum('ti,ij,tj->t',A,cov,A)[:,None]*tau2[None,:]+v
    w=aa/np.maximum(aa+s2,1e-12)
    return w*x+(1-w)*other_mean(x),w

def pooled_loo(a,groups):
    # Leave-coordinate-out aggregation to avoid estimating a hyperparameter
    # from the same coordinate noise to which the shrinkage is applied.
    out=np.empty_like(a,float)
    for g in sorted(set(groups)):
        ids=np.flatnonzero(groups==g);q=a[...,ids]
        if len(ids)==1:out[...,ids]=q
        else:out[...,ids]=(q.sum(-1,keepdims=True)-q)/(len(ids)-1)
    return out

def run(seed,case,blend=False):
    rng=np.random.default_rng(np.random.SeedSequence([seed,CASES.index(case)]))
    group,tau,cov=groups_for(seed,rng,case)
    mean=rng.normal(size=D)*np.linspace(1.,.2,D)
    theta=mean+np.linalg.cholesky(cov)@rng.normal(size=(T,D))*tau
    # support heterogeneity by observable numerical feature strata
    task_scale=np.array([.55,.8,1.,1.35,1.8])
    block_noise=np.tile([.6,1.,1.5,.8],D//BS//4)[group]
    noise=task_scale[:,None]*block_noise[None,:]
    e1,e2,ev=[rng.normal(size=(T,D)) for _ in range(3)]
    # independent validation coefficient estimate; paired across methods/n.
    # Validation has twice training-mean variance, and is not used by EB.
    random_groups=group[rng.permutation(D)]
    # Two generic prediction geometries: overall widespread support, and a
    # diagnostic contrast distribution emphasizing some low-support strata.
    g_level=np.tile([4.,2.,1.,.25],D//BS//4)[group];g_level=g_level/g_level.mean()
    g_contrast=np.tile([.1,.3,1.,5.],D//BS//4)[group];g_contrast=g_contrast/g_contrast.mean()
    rows=[]
    for n in SIZES:
        s2=noise**2*50/n*.16
        y1=theta+np.sqrt(2*s2)*e1;y2=theta+np.sqrt(2*s2)*e2
        x=(y1+y2)/2;v=theta+np.sqrt(2*s2)*ev
        raw_noise=(y1-y2)**2/4
        raw_between=np.var(x,axis=0,ddof=1)
        def estimate(groups):
            sh=np.maximum(pooled_loo(raw_noise,groups),1e-8)
            tauhat=np.maximum(pooled_loo(raw_between,groups)-sh.mean(0),0.)
            return sh,tauhat
        cand={}
        cand['local']=(x,np.ones_like(x))
        cand['complete_pool']=(np.broadcast_to(x.mean(0),x.shape),np.full_like(x,1/T))
        for name,gg in [('global_eb',np.zeros(D,int)),('block_eb',group),('random_block_eb',random_groups)]:
            sh,tauhat=estimate(gg);cand[name]=pooling(x,sh,tauhat)
        # Coordinate-level tau from its own contrasts; noise scales still
        # pooled from *other* coordinates in observable block.
        sh,_=estimate(group);tauhat=np.maximum(raw_between-sh.mean(0),0.)
        cand['coordinate_eb']=pooling(x,sh,tauhat)
        # One global weight selected using independent validation, then fixed.
        # Complete pooling is included (weight=1/T); no true theta in model choice.
        w=min(np.linspace(0,1,21),key=lambda w:np.mean((w*x+(1-w)*other_mean(x)-v)**2))
        cand['validation_global']=(w*x+(1-w)*other_mean(x),np.full_like(x,w))
        if blend:
            # Both candidate estimates depend only on train. Conditional on
            # candidate estimates the validation objective estimates true
            # squared error plus a candidate-independent noise constant.
            # One global scalar or cross-coordinate block scalar, no truth.
            p0,w0=cand['block_eb'];p1,w1=cand['coordinate_eb'];delta=p1-p0
            u=np.sum(delta*(v-p0),axis=0);den=np.sum(delta**2,axis=0)
            alpha=float(np.clip(u.sum()/max(den.sum(),1e-12),0,1))
            cand['global_blend']=(p0+alpha*delta,w0+alpha*(w1-w0))
            au=pooled_loo(u,group);ad=pooled_loo(den,group)
            # A tiny regularizer toward global mixing to avoid instability
            # of a noisy small block; fixed before the fresh-seed run.
            prior=.25*float(np.mean(den))
            ab=np.clip((au+prior*alpha)/np.maximum(ad+prior,1e-12),0,1)
            cand['block_blend']=(p0+ab*delta,w0+ab*(w1-w0))
            # Discrete global selection using the same validation estimates.
            best=min(('block_eb','coordinate_eb'),key=lambda m:np.mean((cand[m][0]-v)**2))
            cand['validated_choice']=cand[best]
        # Diagnostic unfair reference with known generative covariance/scales.
        cand['known_covariance']=pooling(x,s2,tau**2,cov)
        w=tau[None,:]**2/(tau[None,:]**2+s2)
        cand['known_mean']=(w*x+(1-w)*mean,w)
        for name,(pred,w) in cand.items():
            err=(pred-theta)**2
            invariant=tau==0;variable=tau>=.35
            rows.append(dict(seed=seed,condition=case,n=n,method=name,
                coefficient_mse=float(err.mean()),level_mse=float((err*g_level).mean()),
                contrast_mse=float((err*g_contrast).mean()),worst_task_mse=float(err.mean(1).max()),
                invariant_mse=float(err[:,invariant].mean()),variable_mse=float(err[:,variable].mean()),
                mean_local_weight=float(w.mean()),invariant_local_weight=float(w[:,invariant].mean()),variable_local_weight=float(w[:,variable].mean())))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--first',type=int,default=73101);p.add_argument('--seeds',type=int,default=200);p.add_argument('--out',type=Path,default=Path('sharing_results'));p.add_argument('--blend',action='store_true');a=p.parse_args()
    rows=[]
    for seed in range(a.first,a.first+a.seeds):
        for c in CASES:rows+=run(seed,c,a.blend)
    write_rows(a.out/'runs.tsv',rows)
    g=defaultdict(list)
    for r in rows:g[r['condition'],r['n'],r['method']].append(r)
    means=[]
    for (c,n,m),rr in sorted(g.items()):
        v=dict(condition=c,n=n,method=m,n_seeds=len(rr))
        for key in ('coefficient_mse','level_mse','contrast_mse','worst_task_mse','invariant_mse','variable_mse','mean_local_weight','invariant_local_weight','variable_local_weight'):
            vv=np.array([x[key] for x in rr]);v[key]=float(vv.mean())
            if key.endswith('mse'):v[key+'_se']=float(vv.std(ddof=1)/np.sqrt(len(vv)))
        means.append(v)
    write_rows(a.out/'means.tsv',means)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,tasks=T,features=D,block_size=BS,conditions=CASES,n=SIZES,methods=METHODS+('global_blend','block_blend','validated_choice') if a.blend else METHODS,blend=a.blend,notes='Known covariance and known mean unfair oracle diagnostics. Block metadata provided without variance magnitudes. Paired nested noise draws, abstract coefficient estimates instead of real feature learners.'),indent=2)+'\n')
if __name__=='__main__':main()
