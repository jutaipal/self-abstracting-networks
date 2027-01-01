"""Frozen bank-level folds and one separately saved all-bank editor."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.cluster.vq import kmeans2, vq
from scipy.spatial.distance import cdist

try:
    from san.hasa.urhasa import UrHASA
except ImportError:  # Optional: only required when re-running full onset discovery training
    UrHASA = None  # type: ignore[assignment]
try:
    from ..syllables.discover import grams
except ImportError:
    grams = None  # type: ignore[assignment]
from .data import load, BANKS, HERE, ONSETS, RATE, VOWELS
from .model import analyze, rows, spectrum, fit, render, shift, CENTERS

SEED = 21403


def write(dest, value):
    dest.write_text(json.dumps(value,allow_nan=False,indent=2)+'\n')


def split(data, test):
    training = {b:panel for b,panel in data.items() if b!=test}
    if len(training)!=2 or set(training)|{test}!=set(BANKS):
        raise ValueError('need a whole voicebank holdout')
    return training


def rms(delta):
    return np.sqrt(np.mean(delta**2,axis=-1))


def transfer(data, test):
    training = split(data,test)
    profiles = {b:fit({b:p}) for b,p in training.items()}
    profiles['pool'] = fit(training)
    # Bare labels given. Target and other test clips are for scoring only.
    held = data[test]
    ref = rows(held)
    scores, log = {}, []
    a,b = np.where(~np.eye(5,dtype=bool))
    zero = ref[:,a]-ref[:,b]
    scores['unchanged'] = dict(db=float(rms(zero).mean()))
    for name,p in profiles.items():
        correction = np.array([shift(p,VOWELS[i],VOWELS[j]) for i,j in zip(a,b)])
        latent = rms(zero+correction)
        errors = []
        for r,(key,row) in enumerate(held.items()):
            for q,(i,j) in enumerate(zip(a,b)):
                src,tgt = VOWELS[i], VOWELS[j]
                x = row[src]
                y = render(x,p,src,tgt)
                if len(x)!=len(y) or not np.isfinite(y).all():
                    raise ValueError('invalid render')
                dist = rms(spectrum(y)-ref[r])
                errors.append(float(dist[j]))
                log.append([name,key,src,tgt,float(rms(zero[r,q])),float(latent[r,q]),
                            float(dist[j]),VOWELS[dist.argmin()]])
        subset = log[-len(errors):]
        scores[name] = dict(predicted_db=float(latent.mean()),db=float(np.mean(errors)),
                            improved=sum(e[6]<e[4] for e in subset),
                            nearest=sum(e[7]==e[3] for e in subset),n=len(subset))
    null = []
    for perm in permutations(range(5)):
        p = profiles['pool'][list(perm)]
        delta = np.clip(.7*(p[b]-p[a]),-16.,16.)
        null.append(float(rms(zero+delta).mean()))
    return dict(training=list(training),scores=scores,permuted_predictions=null,
                as_good=sum(value<=null[0]+1e-10 for value in null),
                columns=['fit','row','from','to','unchanged','predicted','rendered','nearest'],trials=log)


def describe(bank):
    # One fixed-length trajectory per token. No file metadata or absolute time.
    out = []
    for c in ONSETS[1:]:
        for v in VOWELS:
            u,_,frames = analyze(bank[c][v])
            z = frames[:,::3]
            sample = np.column_stack([np.interp(np.linspace(.035,.96,24),u,y) for y in z.T])
            out.append(sample)
    return np.array(out)


def onset(data, test):
    train, = [k for k in BANKS[:2] if k!=test]
    x,y = describe(data[train]),describe(data[test])
    count = len(x)
    book = kmeans2(x.reshape(-1,x.shape[-1]),8,iter=25,minit='++',seed=SEED,missing='raise')[0]
    z = np.concatenate((x,y))
    ids = [vq(t,book)[0] for t in z]
    rng = np.random.default_rng(SEED)
    shuffled = [rng.permutation(t) for t in ids]
    def tokens(paths,k):
        return np.sqrt(grams(paths,k,8))
    if not np.array_equal(tokens(ids,1), tokens(shuffled,1)):
        raise ValueError('unstable marginal')
    glob = np.column_stack((z.mean(1),z.std(1)))
    attack = np.column_stack((z[:,:4].mean(1),z[:,4:9].mean(1),z[:,:6].mean(1)-z[:,12:20].mean(1)))
    def scale(t):
        center = t[:count].mean(0)
        return (t-center)/max(1e-8,np.linalg.norm(t[:count]-center)/np.sqrt(count))
    marginal = np.column_stack((scale(glob), scale(tokens(ids,1))))
    def order(paths):
        return scale(np.column_stack([tokens(paths,k) for k in (2,3,4)]))
    trials = {}
    truth = np.repeat(ONSETS[1:],5)
    for mode,t in [('global',marginal),('ordered',np.c_[marginal,order(ids)]),
                   ('shuffled',np.c_[marginal,order(shuffled)]),('attack',scale(attack)),
                   ('combined',np.c_[marginal,order(ids),scale(attack)])]:
        means = np.array([t[:count][truth==c].mean(0) for c in ONSETS[1:]])
        pred = np.array(ONSETS[1:])[cdist(t[count:],means).argmin(1)]
        votes = [int((np.repeat(p,5)==pred).sum()) for p in permutations(ONSETS[1:])]
        trials[mode] = dict(correct=votes[0],pred=pred.tolist(),as_good=sum(n>=votes[0] for n in votes),
                             null_hist=np.bincount(votes).tolist())
    return dict(training=train,actual=truth.tolist(),scores=trials)


def discover(data):
    # Anonymous, balanced CV tokens. Paired views on one bank at a time.
    result = {}
    for bank,panel in data.items():
        spectra = rows(panel)
        x = (spectra-spectra.mean(1,keepdims=True)).reshape(-1,len(CENTERS))
        ix = np.random.default_rng(SEED).permutation(len(x))
        other = x[:,::2]
        model = UrHASA.primitives(x[ix],other[ix],minimum=2,floor=.12)
        labels = np.tile(list(VOWELS),len(panel))[ix]
        z = np.array(model.groups)
        groups = [dict(Counter(labels[z==c].tolist())) for c in np.unique(z)]
        result[bank] = dict(groups=groups,order=ix.tolist(),assignments=z.tolist(),curve=model.curve)
    return result


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    data,log = load(root)
    if log!=json.loads((HERE/'units.json').read_text()):
        raise ValueError('different fitted units')
    outcome = {b:transfer(data,b) for b in BANKS}
    values = np.mean([row['permuted_predictions'] for row in outcome.values()],axis=0)
    report = dict(seed=SEED,transfer=outcome,macro_permutations=values.tolist(),
                  onset={b:onset(data,b) for b in BANKS[:2]},induction=discover(data))
    write(out/'validation.json',report)
    pooled = fit(data)
    write(out/'profile.json',dict(version=1,seed=SEED,vowels=VOWELS,sample_rate=RATE,
          centres_hz=CENTERS.tolist(),banks=list(data),centered_db=pooled.tolist(),
          units_sha256=sha256((HERE/'units.json').read_bytes()).hexdigest(),
          notices=['notices/'+b+'.txt' for b in BANKS]))
    for b,d in outcome.items():
        print(b,d['scores'],'null',d['as_good'])
        print('groups',report['induction'][b]['groups'])
    for b,d in report['onset'].items():
        print(b,{k:v['correct'] for k,v in d['scores'].items()})
    print('macro null',sum(values<=values[0]+1e-10))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
