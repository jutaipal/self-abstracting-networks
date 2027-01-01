"""Signed replication under independent sign flips of whole null blocks."""
import numpy as np


def upper_p(blocks):
    """Columns are frozen hypotheses. Rows are independent reflection units.

    Under the complete null the joint law must be invariant to independent
    changes of row signs. This is a conservative Rademacher tail bound.
    """
    b=np.asarray(blocks,dtype=float)
    if b.ndim!=2 or not len(b) or not np.isfinite(b).all():
        raise ValueError("expected finite (blocks,candidates) scores")
    scale=np.abs(b).max(0)
    b=b/np.where(scale>0,scale,1.)
    return np.exp(-.5*np.maximum(0.,b.sum(0))**2 / np.maximum(np.sum(b*b,0),1.e-300))


def screen_tasks(tasks, engine, robust=True):
    """Call the pinned training functions. Never pass confirmation or test labels."""
    energy=0.
    coef=[]
    se=[]
    caps=[]
    means=[]
    intercepts=[]
    for x,y in tasks:
        weights,_=engine._task_robust_weights(x,y,"robust" if robust else "gaussian_ols")
        b,s,z=engine._weighted_univariate_stats(x,y,weights)
        coef.append(b)
        se.append(s)
        means.append(np.average(x,axis=0,weights=weights))
        intercepts.append(np.average(y,weights=weights))
        if robust:
            half=[engine._weighted_univariate_stats(x[i::2],y[i::2],weights[i::2])[2]
                  for i in (0,1)]
            energy+=half[0]*half[1]
        else:
            energy+=z*z
        caps.append(max(2*np.median(np.abs(y)),1.e-6))
    m=len(tasks)
    rank=energy/np.sqrt(m) if robust else (energy-m)/np.sqrt(2*m)
    ids=[int(i) for i in np.argsort(-rank,kind="stable")[:6] if rank[i]>=3.6]
    w=np.array(coef)[:,ids]
    noise=(np.array(se)[:,ids]**2).mean(0)
    shrink=np.maximum(0.,1-noise/np.maximum((w*w).mean(0),1.e-16))
    return ids,w*shrink,np.array(caps),np.array(means)[:,ids],np.array(intercepts)


def reflection_gate(train,confirm,engine,*,robust=True,clip=True,alpha=.05):
    """Zero-centred complete-null test. Nuisance intercepts require other blocks."""
    ids,b,cap,mean,offset=screen_tasks(train,engine,robust)
    blocks=[]
    for i,(x,y) in enumerate(confirm):
        response=np.clip(y,-cap[i],cap[i]) if clip else y
        blocks.append((x[:,ids]-mean[i])*b[i]*response[:,None])
    p=upper_p(np.concatenate(blocks))
    weight=1/np.arange(1,len(ids)+1,dtype=float)**2
    take=p<=alpha*weight/weight.sum() if ids else np.zeros(0,bool)
    return ids,np.array(ids,dtype=int)[take],b[:,take],offset-np.sum(mean[:,take]*b[:,take],axis=1)
