"""Fixed data split and whole-trajectory feature selection for the retention audit."""
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA

HERE = Path(__file__).resolve().parent
LENGTH = np.array([0,236,330,426,518,607])
BUDGET = np.array([50,100,200])
SEED = 872303


def records(folder,split):
    names, runs, keys, future = [],[],[],[]
    for row in (HERE/'inputs.sha256').read_text().splitlines():
        digest,name = row.split()
        l,c,r = int(name[3]),int(name[9]),int(name[11])
        group = 'test' if l in (2,4) else 'validation' if r==3 else 'train'
        if group!=split:
            continue
        path = folder/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        time,a = np.loadtxt(path,delimiter=',',skiprows=1,usecols=(0,1),unpack=True)
        assert len(time)==6000 and np.allclose(time,np.arange(6000)/100)
        a = np.rint(a[::10]*1000).astype(np.int64)
        w = np.lib.stride_tricks.sliding_window_view(a,4)
        keys.append(np.column_stack((np.full(len(w),LENGTH[l]),w[:,2],w[:,1],w[:,0])))
        future.append(w[:,3])
        runs.append(np.full(len(w),len(names)))
        names.append(name)
    assert len(names)==dict(train=18,validation=9,test=18)[split]
    return names,np.concatenate(runs),np.vstack(keys),np.concatenate(future)


def readings(x):
    # Synthesize a small causal language with the repository's probe writer.
    # A probe yields identical upper and lower endpoints here. No targets.
    length = x[:,0]/1000.
    base = x[:,1:].astype(float)
    actions = {}
    def take(i):
        return lambda s: (base[:,i],0) if s is None else None
    for i in range(3):
        actions['angle'+str(i)] = take(i)
    actions['difference'] = lambda s: (base[:,0]-base[:,1],0) if s is None else None
    actions['second_difference'] = lambda s: (base[:,0]-2*base[:,1]+base[:,2],0) if s is None else None
    def transform(fn):
        return lambda s: (fn(s[0]),1) if s is not None and s[1]==0 else None
    actions['divide_length'] = transform(lambda a:a/length)
    actions['cube'] = transform(lambda a:(a/1000.)**3*1000.)
    def read(s):
        return None if s is None else (s[0],s[0])
    probes = ExperimentalUrHASA.probes(None,actions,{'read':read},depth=2)
    return {'/'.join(p.word):p.low for p in probes}


def matrix(bank,terms):
    return np.column_stack([np.ones(len(next(iter(bank.values()))))]+[bank[t] for t in terms])


def select(x,y):
    bank = readings(x)
    names = list(bank)
    assert names[0]=='angle0'
    folds = [x[:,0]==l for l in np.unique(x[:,0])]
    # Prefix is always current angle. Other choices are learned. Evaluate
    # all models from tiny Gram matrices; residuals scored on entire lengths.
    U = matrix(bank,names)
    gram = [(U[~v].T@U[~v],U[~v].T@y[~v],U[v],y[v]) for v in folds]
    summary = []
    for n in range(4):
        for subset in combinations(range(1,len(names)),n):
            ix = [0,1]+[i+1 for i in subset]
            errors = []
            for g,b,a,t in gram:
                w = np.linalg.lstsq(g[np.ix_(ix,ix)],b[ix],rcond=1e-12)[0]
                errors.append(float(np.sqrt(np.mean((a[:,ix]@w-t)**2))))
            terms = [names[i-1] for i in ix[1:]]
            summary.append((max(errors),len(terms),terms,errors))
    score,_,terms,errs = min(summary)
    # Use direct least squares on the complete training matrix for deployment.
    coef = np.linalg.lstsq(matrix(bank,terms),y,rcond=None)[0]
    return dict(terms=terms,coef=coef.tolist(),fold_rmse=errs,
                worst=score,models=len(summary),terms_available=names)


def forecast(x,model):
    return matrix(readings(x),model['terms'])@np.array(model['coef'])


def envelopes(x,y):
    key,inv = np.unique(x,axis=0,return_inverse=True)
    inv=inv.ravel()
    low = np.full((len(key),y.shape[1]),np.iinfo(np.int64).max)
    high = np.full_like(low,np.iinfo(np.int64).min)
    np.minimum.at(low,inv,y)
    np.maximum.at(high,inv,y)
    return key,low,high,inv


def shifts(y,run,seed):
    rng = np.random.default_rng(seed)
    z = y.copy()
    delta = []
    for i in np.unique(run):
        m = run==i
        # Nonzero 3 to 56.7 second offsets. Preserve the series within each file.
        k = int(rng.integers(30,m.sum()-29))
        z[m] = np.roll(y[m],k)
        delta.append(k)
    return z,delta
