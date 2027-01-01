"""Opt-in whole-acquisition candidate generator, without a homology calculation."""
import numpy as np
from san.hasa.topology import ReversibleTopologicalPeeler
from layer1_views import oval_fit,oval_view,trace_views,compose,promote,GROUP


def group_radii(train,x):
    peeler=ReversibleTopologicalPeeler(alpha=.15,gate="bh_fdr",audit_each_topology=False).fit(train)
    if not np.allclose(peeler.reconstruct(),peeler.X_std_train_,atol=1e-11,rtol=1e-11):
        raise ArithmeticError("reconstruction")
    groups=[m.dims for m in peeler.manifolds_]
    z=(x-peeler.mu_train_)/peeler.sd_train_
    radii=[np.linalg.norm(z[:,g],axis=1) for g in groups]
    return groups,radii


def views(x,trace,blanks,fit):
    """Ordered rows are complete, independent acquisitions. Keep all telemetry."""
    if (x.ndim!=2 or trace.ndim!=2 or blanks.ndim!=2 or x.shape[1]!=blanks.shape[1] or
            len(x)!=len(trace) or trace.shape[1]<2 or not 4<=fit<len(x) or len(blanks)<2 or
            not all(np.isfinite(a).all() for a in (x,trace,blanks))):
        raise ValueError("unaligned acquisitions or invalid fit split")
    groups,radii=group_radii(x[:fit],x)
    oval=np.column_stack([x,oval_view(oval_fit(x[:fit],blanks),x)])
    local,spec=trace_views(trace)
    both=np.column_stack([oval,local,spec])
    return groups,dict(raw=x,oval=oval,squares=np.column_stack([oval,x*x]),
            local=np.column_stack([oval,local]),spectral=np.column_stack([oval,spec]),
            trace=both,group=np.column_stack([oval,*radii]),trace_group=np.column_stack([both,*radii]))


def calibrate(candidates,offsets,fit,end_screen,seed):
    """One correction per complete block. Pass fit, screen and confirmation
    offsets only. Return predictions on the remaining unseen acquisitions."""
    n=len(candidates["raw"])
    if not fit<end_screen<len(offsets)<n or not np.isfinite(offsets).all():
        raise ValueError("expected fit, screen, confirmation and unlabelled partitions")
    pred={"zero":np.zeros(n)}
    terms={}
    for key in GROUP[1:]:
        if len(candidates[key])!=n:
            raise ValueError("different acquisition counts")
        pred[key],terms[key]=compose(candidates[key],offsets[:fit],seed)
    choice=promote(pred,offsets,fit,end_screen,GROUP)
    return pred[choice["selected"]][len(offsets):],choice,terms[choice["selected"]] if choice["selected"]!="zero" else []
