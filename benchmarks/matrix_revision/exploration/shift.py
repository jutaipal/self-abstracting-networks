"""A change of coordinates that leaves train and test outcomes invariant."""
import numpy as np
from fog_cases import generate


def shifted(seed,p):
    train,val,test,k,(ids,ang),live,xp,up,target=generate(seed,p)
    # Same perturbation law for every unlabelled column, including decoys.
    rng=np.random.default_rng([seed,803])
    offsets=np.zeros(len(live)+p.families)
    offsets[k:]=rng.choice([-1.,1.],size=len(offsets)-k)*.35
    def rotate(x,u,off,*rest):
        c,s=np.cos(off),np.sin(off)
        return x*c-u*s,x*s+u*c,*rest
    def inputs(data):
        return rotate(*data[:2],offsets,*data[2:])
    return (inputs(train),inputs(val),inputs(test),k,(ids,ang+offsets[ids]),live,
            *rotate(xp,up,offsets[p.families:]),target)
