"""One-donor consonant recognition. Shared across vowels is only a proxy here."""
from itertools import permutations
from pathlib import Path
import json
import sys

import numpy as np
from scipy.spatial.distance import cdist
from .derive import verified, SEED, grouping, attack_table, PREVIOUS
from ..train import write
from ..data import VOWELS, ONSETS, BANKS
from ..model import analyze

LABELS = ONSETS[1:]
TIMES = np.array([.035,.08,.135,.19,.25,.32,.40])


def trajectory(x):
    u,z,spec = analyze(x)
    stable = (u>=.48)&(u<=.83)
    mag = abs(z)
    power = mag**2
    total = power.sum(0)
    env = 10*np.log10(total+1e-14)
    part = power/(1.e-15+total)
    noise = -np.sum(part*np.log(part+1.e-15),axis=0)
    tilt = 10*np.log10(1.e-9+part[240:].sum(0))
    # Relative periodicity cancels some of the pitch and microphone difference.
    ac = np.fft.irfft(power,axis=0)
    periodic = ac[50:320].max(0)/(ac[0]+1.e-12)
    def relative(t):
        a = t-np.median(t[stable],axis=0)
        if t.ndim==1:
            return np.interp(TIMES,u,a)
        return np.stack([np.interp(TIMES,u,s) for s in a.T],axis=1)
    return relative(spec), np.array([relative(t) for t in [env,noise,tilt,periodic]])


def features(bank):
    out = [trajectory(bank[c][v]) for c in LABELS for v in VOWELS]
    return tuple(np.stack(q).reshape(6,5,*q[0].shape) for q in zip(*out))


def distances(x,y):
    a = x.reshape(6,5,-1)
    b = y.reshape(6,5,-1)
    # The test block only supplies queries.
    def score(ref,query):
        dist = cdist(query,ref.mean(1),'sqeuclidean')
        scale = np.sum(np.var(ref.reshape(-1,ref.shape[-1]),axis=0))
        return dist/max(scale,1.e-12)
    inner = np.stack([score(np.delete(a,i,axis=1),a[:,i]) for i in range(5)])
    hit = int((inner.argmin(2)==np.arange(6)[None,:]).sum())
    return score(a,b.reshape(30,-1)),hit


def grade(dist):
    pred = np.array(LABELS)[dist.argmin(1)]
    perm = np.array([np.repeat(p,5) for p in permutations(LABELS)])
    counts = (perm==pred).sum(1)
    return dict(hits=int(counts[0]),pred=pred.tolist(),as_good=int((counts>=counts[0]).sum()),
                null=np.bincount(counts).tolist())


def compare(train,query,groups):
    def blocks(data):
        x,f = data
        full = [x[:,:,:,groups==j] for j in np.unique(groups)]
        return full+[f[:,:,j] for j in range(4)]
    scores = [distances(a,b) for a,b in zip(blocks(train),blocks(query))]
    dist = np.array([d for d,_ in scores])
    hits = np.array([h for _,h in scores])
    w = np.maximum(hits-5,0)+1
    return dict(group_ids=groups.tolist(),in_sample_vowel_cv=hits.tolist(),
                uniform=grade(dist.mean(0)), learned=grade(np.average(dist,axis=0,weights=w)))


def run(root,out):
    data = verified(root)
    prior = json.loads((PREVIOUS/'validation.json').read_text())['onset']
    folds = json.loads((out/'folds.json').read_text())
    result = {}
    for t in BANKS[:2]:
        d, = [b for b in BANKS[:2] if b!=t]
        train = features(data[d])
        g,trace = grouping([attack_table(data[d])])
        vf = folds['vowel'][t]
        if t in vf['banks'] or d not in vf['banks']:
            raise ValueError('invalid donor partition')
        v = np.array(vf['groups'])
        query = features(data[t])
        s = {mode:compare(train,query,z) for mode,z in [
              ('all',np.zeros_like(g)),('induced',g),('vowel',v),
              ('shuffled',np.random.default_rng(SEED).permutation(g))]}
        result[t] = dict(training=d,order=np.repeat(LABELS,5).tolist(),hierarchy=trace,
                         scores=s,earlier=prior[t]['scores'])
        print(t,[(k,z['uniform']['hits'],z['learned']['hits'],z['in_sample_vowel_cv']) for k,z in s.items()])
    write(out/'attacks.json',result)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
