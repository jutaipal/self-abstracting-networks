"""Calibrate three signed context models on donors and archive exact counts."""
from pathlib import Path
import sys
import numpy as np
from san.hasa.interaction_reader import features, gram, causal, context
from benchmarks.weighted_translation.return_code.run import get_models, PREVIOUS, DONORS
from benchmarks.nonlinear_transfer.discover import probabilities
from benchmarks.recipient_transfer.prepare import store
from .induce import apply,unpack


def condition(program):
    return lambda t,q,a,r: apply(program,1,q,a,r) if t else apply(program,0,q,a)


def covariates(net,mode,program):
    measured = features(net,mode,condition(program) if mode==2 else None)
    result = []
    for x,z,w in zip(measured,features(net,mode),net.weights[1:],strict=True):
        g = gram(x)
        np.testing.assert_array_equal(g,gram(z))
        result.append((g,np.where(np.signbit(w),1,-1)))
    return result


def run(out):
    program = unpack((out/"writer.txt").read_text().strip())
    donors = get_models(PREVIOUS,0)
    rows = {}
    for mode in range(3):
        n,hit = np.zeros(8,int),np.zeros(8,int)
        for k in DONORS:
            for g,s in covariates(donors[k],mode,program):
                p,c = context(causal(g,0),s)
                n += np.bincount(c[p!=0],minlength=8)
                hit += np.bincount(c[p==s],minlength=8)
        rows[mode] = dict(n=n.tolist(),hit=hit.tolist(),prob=probabilities(n,hit).tolist())
        print(mode,rows[mode])
    store(out/"bins.json",rows)


if __name__=="__main__":
    run(Path(sys.argv[1]))
