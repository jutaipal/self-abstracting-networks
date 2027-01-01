"""Opt-in advisory views for entire acquisitions. The caller retains raw evidence."""
from time import perf_counter_ns
from math import comb
import numpy as np
from san.guards.hypersphere import conformal_hypersphere_denoise
from san.hasa.topology import ReversibleTopologicalPeeler
from san.visionary.semantic_composer import SemanticComposer


def oval_fit(x, blanks):
    """Whiten from fit data, set shell radius on separate instrument blanks."""
    x=np.asarray(x,dtype=float)
    mu=x.mean(axis=0)
    cov=np.cov(x,rowvar=False)
    root=np.linalg.cholesky(cov+np.eye(x.shape[1])*1.e-6)
    white=np.linalg.solve(root,(blanks-mu).T).T
    threshold=conformal_hypersphere_denoise(
        np.zeros(x.shape[1]),null_values=white,alpha=0.05,mode="l2_ball")["tau"]
    return mu,root,threshold


def oval_view(fit,x):
    mu,root,tau=fit
    radius=np.linalg.norm(np.linalg.solve(root,(x-mu).T).T,axis=1)
    return np.column_stack([radius,np.maximum(0.,radius-tau)])


def trace_views(trace):
    """Trace order is meaningful. Peaks use both signs, spectrum excludes DC."""
    z=trace-trace.mean(axis=1,keepdims=True)
    loc=np.column_stack([np.max(abs(z),axis=1),np.max(abs(np.diff(z,axis=1)),axis=1)])
    spectrum=abs(np.fft.rfft(z,axis=1)[:,1:])/np.sqrt(trace.shape[1])
    peak=spectrum.max(axis=1)
    spec=np.column_stack([peak,peak/np.maximum(1e-10,np.linalg.norm(spectrum,axis=1))])
    return loc,spec


def fit_peeler(x):
    p=ReversibleTopologicalPeeler(alpha=0.15,gate="bh_fdr",audit_each_topology=True)
    p.fit(x).fit_topology_directed_generators(x)
    if not np.allclose(p.reconstruct(),p.X_std_train_,rtol=1e-11,atol=1e-11):
        raise ArithmeticError("peeling lost information")
    return p


def propose(x,trace,blanks,fit):
    """X contains one row of telemetry per acquisition. No target argument."""
    if len(x)!=len(trace) or len(x)<=fit or not all(np.isfinite(a).all() for a in (x,trace,blanks)):
        raise ValueError("invalid or incomplete batch")
    t=perf_counter_ns()
    shell=oval_fit(x[:fit],blanks)
    oval=np.column_stack([x,oval_view(shell,x)])
    t1=perf_counter_ns()
    peak,spec=trace_views(trace)
    basic=np.column_stack([oval,peak,spec])
    poly=np.column_stack([oval,x*x])
    t2=perf_counter_ns()
    peel=fit_peeler(x[:fit])
    directed=peel.generate_topology_directed_features(x)
    z=(x-peel.mu_train_)/peel.sd_train_
    radii=[np.linalg.norm(z[:,m.dims],axis=1) for m in peel.manifolds_]
    group=np.column_stack([oval,*radii])
    t3=perf_counter_ns()
    top=directed.X_features
    views=dict(raw=x,oval=oval,hard=x[:,peel.mask_],peeled=np.column_stack([x[:,peel.mask_],top]),
               topology=np.column_stack([oval,top]),squares=poly,group=group,
               local=np.column_stack([oval,peak]),spectral=np.column_stack([oval,spec]),
               trace=basic,trace_group=np.column_stack([basic,*radii]),
               mixed=np.column_stack([basic,top]))
    info=dict(threshold=float(shell[2]),features=directed.feature_names,
              shapes=[m.to_dict() for m in peel.manifolds_],kept=np.flatnonzero(peel.mask_).tolist(),
              dormant=list(peel.dormant_indices_),sizes={k:v.shape[1] for k,v in views.items()},
              reconstruction=float(np.max(abs(peel.reconstruct()-peel.X_std_train_))))
    return views,info,dict(oval=t1-t,trace_squares=t2-t1,peeler=t3-t2)


def compose(view,y_fit,seed):
    """One response for each independent source. Standardise on fit only."""
    n=len(y_fit)
    if not view.shape[1]:
        return np.full(len(view),y_fit.mean()),[]
    mu=view[:n].mean(axis=0)
    sd=view[:n].std(axis=0)
    z=(view-mu)/np.where(sd<1e-9,1.,sd)
    sc=SemanticComposer().compose_numeric(
        z[:n],y_fit,groups=np.arange(n),seed=seed,
        max_common_terms=6,max_context_gates=3,max_dormant_recoveries=3)
    prediction=sc.predict(z).mean
    if not np.isfinite(prediction).all():
        raise ArithmeticError("non-finite prediction")
    return prediction,sc.explain_terms()


def mse(y,pred):
    return float(np.mean((y-pred)**2))


BASE=("zero","raw","oval")
SIMPLE=BASE+("squares","local","spectral","trace")
GROUP=SIMPLE+("group","trace_group")
FULL=GROUP+("topology","mixed")


def promote(pred,y_dev,fit,end_screen,family):
    """Freeze the challenger before looking at confirmation. Never see test labels."""
    screen=slice(fit,end_screen)
    confirm=slice(end_screen,len(y_dev))
    def select(keys):
        return min(keys,key=lambda k:mse(y_dev[screen],pred[k][screen]))
    base=select(BASE)
    alt=select(family)
    gain=(y_dev[confirm]-pred[base][confirm])**2-(y_dev[confirm]-pred[alt][confirm])**2
    n=int(np.sum(gain!=0))
    wins=int(np.sum(gain>0))
    prob=sum(comb(n,i) for i in range(wins,n+1))/(2**n)
    use=bool(prob<=0.05 and gain.mean()>0)
    return dict(base=base,proposed=alt,selected=alt if use else base,accepted=use,
                wins=wins,non_ties=n,p=prob,delta=float(gain.mean()))
