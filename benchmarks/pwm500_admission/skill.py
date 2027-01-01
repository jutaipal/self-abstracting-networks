"""Intervention audit, downstream of every fitted model and policy decision."""
import numpy as np


def energy_skill(t,d):
    t,d=np.asarray(t,dtype=float),np.asarray(d,dtype=float)
    if t.shape!=d.shape or not np.isfinite([t,d]).all() or not (t*t).sum()>0:
        raise ValueError("need paired finite responses and nonzero truth energy")
    return 1.-float(((t-d)**2).sum()/(t*t).sum())


def audit(t,d,rare,decoy):
    """t and d have dimensions feature x replicate x output."""
    if t.shape!=d.shape or t.ndim!=3 or t.shape[1]%2 or np.any(rare&decoy):
        raise ValueError("invalid paired design")
    p=d.mean(1)
    y=t.mean(1)
    strength=np.linalg.norm(p,axis=-1)
    first,second=np.array_split(np.flatnonzero(decoy),2)
    cutoff=np.quantile(strength[first],.95)
    strong=strength[rare]>cutoff
    def wins(true,pred,limit):
        return np.sum((true-pred)**2,axis=-1)<limit*np.sum(true**2,axis=-1)
    def hits(sign):
        ok=strong&wins(sign*y[rare],p[rare],.5)
        for half in np.array_split(np.arange(t.shape[1]),2):
            ok&=wins(sign*t[rare][:,half].mean(1),d[rare][:,half].mean(1),1.)
        return ok
    pos=hits(1)
    neg=hits(-1)
    # Exact conditional average over all independent whole-vector sign flips.
    chance=.5*(pos.mean()+neg.mean())
    return dict(skill=energy_skill(y[rare],p[rare]),calibrated=pos.mean(),
                sign_chance=chance,net_hit=pos.mean()-chance,
                holdout_decoy=np.mean(strength[second]>cutoff),threshold=cutoff)
