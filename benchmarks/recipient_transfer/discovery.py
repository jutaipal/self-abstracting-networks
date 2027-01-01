"""Reproduce the donor-only measurements behind the causal predictor design."""
from pathlib import Path
import sys

import numpy as np

from san.hasa.residual_transfer import _plan, split_residual, lattice
from .prepare import DONORS, PREVIOUS, get_models, store


def length(a):
    return min(_plan(a)[0],sum(_plan(r)[0] for r in split_residual(a)))


def corr(a,b):
    a,b = np.broadcast_arrays(a,b)
    return float(np.corrcoef(a.ravel(),b.ravel())[0,1])


def scan(net):
    results = {}
    for idx in (0,2):
        a,b,c = lattice(net,11)
        target = a.T if idx==0 else c
        v = net.weights[1].astype(float)
        v = v if idx==0 else v.T
        profiles = v-v.mean(0)
        centered = np.tril(profiles@profiles.T,-1)@target
        raw = np.clip(np.rint((b if idx==0 else b.T)/64),-127,127).astype(np.int64)
        lower = np.tril(raw@raw.T,-1)
        feature = lower@target
        n = len(target)
        record = results[idx] = dict(centered_corr=corr(target,centered),
                                    bias_corr=corr(net.weights[idx],net.biases[idx][None,:]))
        def gain(x,h):
            return float((x*h).sum()*65536./(h*h).sum())
        def size(t):
            return length(t.T if idx==0 else t)
        record["quartiles"] = [gain(x,h) for x,h in zip(np.array_split(target,4),
                                                         np.array_split(feature,4))]
        for name,h in (
            ("constant",feature),
            ("fast",feature*(2*n)/(2*np.arange(n)[:,None]+n//2)),
            ("discount",feature*(2*n)/(2*np.arange(n)[:,None]+n)),
            ("triangular",np.linalg.solve(np.eye(n)+lower*(10 if idx==0 else 14)/65536,feature))):
            scale = gain(target,h)
            r = target-np.rint(h*scale/65536).astype(np.int64)
            record[name] = dict(gain=scale,gross=size(target)-size(r))
    return results


def run(out):
    pilot = {}
    for offset in (0,1000):
        group = get_models(PREVIOUS,offset)
        for k in DONORS:
            pilot[k+offset] = scan(group[k+offset])
    store(out/"discovery.json",pilot)
    for j in (0,2):
        print(j,np.mean([v[j]["centered_corr"] for v in pilot.values()]),
              np.mean([v[j]["quartiles"] for v in pilot.values()],axis=0))


if __name__=="__main__":
    run(Path(sys.argv[1]))
