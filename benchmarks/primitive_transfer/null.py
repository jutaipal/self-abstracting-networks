"""Exploratory donor-label-free permutations. Keep recipients fixed as one panel."""
from pathlib import Path
import sys
import numpy as np

from benchmarks.float_primitives.pilot import store
from san.hasa import FrozenExpressions, TransferSession, learn_vocabulary
from san.hasa.float_primitives import relative_error
from .fit import DONORS,TARGETS,network,shuffle
from .retrieve import Bank


def quantify(sources,targets):
    vocab = learn_vocabulary(sources)
    bank = Bank(FrozenExpressions(sources,vocab),2)
    hits,errors = [],[]
    for net in targets:
        n = 0
        for w in net.weights:
            _,_,sse,norm = bank.fit(w)
            n += int(np.sum(sse<=(.005*norm)**2))
        hits.append(n)
        path = TransferSession(net,vocab)
        for _ in range(4):
            g = path.advance()
        errors.append(relative_error(net,g))
    return dict(hits=hits,total=sum(hits),errors=errors,mean=float(np.mean(errors)))


def run(root,path):
    donors = [network(root,k) for k in DONORS]
    targets = [network(root,k) for k in TARGETS]
    obs = quantify(donors,targets)
    draws = {}
    for seed in range(190100,190139):
        sources = [shuffle(net,seed*10+i) for i,net in enumerate(donors)]
        draws[seed] = quantify(sources,targets)
    p_hits = (1+sum(d["total"]>=obs["total"] for d in draws.values()))/(1+len(draws))
    p_error = (1+sum(d["mean"]<=obs["mean"] for d in draws.values()))/(1+len(draws))
    out = dict(observed=obs,draws=draws,p_hits=p_hits,p_error=p_error,
               adjusted_hits=min(1.,2*p_hits),adjusted_error=min(1.,2*p_error))
    store(path,out)
    print(obs["total"],obs["mean"],p_hits,p_error)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
