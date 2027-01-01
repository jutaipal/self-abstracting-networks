"""Frozen source memory, independent calibration episodes and new signed tasks."""
import itertools
import json
from dataclasses import asdict

import numpy as np

from san.hasa.red_plenty import fit_kantorovich_oof_mixer,apply_kantorovich_mixer
from terrain import D, SEEDS, truth, splits
from fit import load, OUT
from evaluate import terms, expand

SHOTS = (0,1,2,4,8)
CAL,TEST,Q = 48,96,32
ALL = tuple(itertools.combinations(range(D),2))


def memory(s):
    _,rec = load('masked',s,'oval')
    library = sorted(tuple(k) for k in rec['history'][-1]['memory'].values() if len(k)==2)
    # Independent post hoc extraction with the same storage budget.
    ordinary,_ = load('masked',s,'ordinary')
    cells = [terms[j] for j in np.argsort(-abs(expand(ordinary))) if len(terms[j])==2]
    return library,sorted(cells[:len(library)])


def ids(x):
    return (x>0).astype(np.int64)@(1<<np.arange(D))


def inputs(s):
    """Uniform binary draws without replacement, excluding every prior input."""
    prior = np.concatenate([ids(x) for x,y in splits(s,'masked',True).values()])
    possible = np.ones(1<<D,dtype=bool)
    possible[prior] = False
    rng = np.random.default_rng([s,691])
    used = rng.choice(np.flatnonzero(possible),size=(CAL+TEST,8+Q),replace=False)
    assert not np.intersect1d(used,prior).size and np.unique(used).size==used.size
    x = (2*((used[:,:,None]>>np.arange(D))&1)-1).astype(np.int8)
    return x,used


def episodes(s,library):
    rng = np.random.default_rng([s,730])
    x,used = inputs(s)
    true = truth(s)[:2]
    role = np.r_[rng.permutation(np.arange(CAL)%2),rng.permutation(np.arange(TEST)%2)]
    sign = rng.choice([-1,1],CAL+TEST)
    # Permute all routes once, preserving pair arity and overlap structure.
    for _ in range(100):
        p = rng.permutation(D)
        shuffled = [tuple(sorted(int(p[i]) for i in k)) for k in library]
        if not set(shuffled)&set(true):
            break
    else:
        raise RuntimeError('failed to obtain unrelated dictionary')
    assert set(library)==set(true), 'designated task requires a covered source route'
    slots = np.array([library.index(true[i]) for i in role])
    col = np.array(ALL)
    all_votes = x[:,:,col[:,0]]*x[:,:,col[:,1]]
    lib = all_votes[:,:,[ALL.index(k) for k in library]]
    decoy = all_votes[:,:,[ALL.index(k) for k in shuffled]]
    designated = np.take_along_axis(lib,slots[:,None,None],axis=2)
    wrong = np.take_along_axis(decoy,slots[:,None,None],axis=2)
    y = sign[:,None]*designated[:,:,0]
    other = [k for k in ALL if k not in set(true+shuffled)]
    routes = rng.choice([ALL.index(k) for k in other],len(role))
    unrelated = sign[:,None]*np.take_along_axis(all_votes,routes[:,None,None],axis=2)[:,:,0]
    features = dict(named=designated,unknown=lib,shuffled=decoy,misnamed=wrong,
                    cold=all_votes,unrelated=designated)
    meta = dict(ids=used,role=role,sign=sign,truth=y,unrelated=unrelated,
                corruption=rng.random(y[:,:8].shape),other=routes,slots=slots)
    return features,meta,shuffled


def logits(votes,support):
    """Exact averaging over routes and their two polarities with 10% nominal flips."""
    k = support.shape[1]
    corr = np.einsum('ijk,ij->ik',votes[:,:k].astype(float),support)
    utility = np.arctanh(.8)*corr
    weights = np.sinh(utility)/np.cosh(utility).sum(1,keepdims=True)
    mean = np.einsum('ijk,ik->ij',votes[:,8:].astype(float),weights)
    z = 2*np.arctanh(np.clip(mean,-1+1.e-8,1-1.e-8))
    consistent = (abs(corr)==k).sum(1)*(2 if k==0 else 1)
    return z,consistent


def mix(real,prior,y,roles):
    return fit_kantorovich_oof_mixer(real[:CAL].ravel(),prior[:CAL].ravel(),
                y[:CAL].ravel(),groups=np.repeat(roles[:CAL],Q))


def assess(p,y):
    p = np.clip(p,1.e-9,1-1.e-9)
    acc = np.where(abs(p-.5)<1.e-9,.5,(p>.5)==y)
    per = acc.mean(1)
    return dict(acc=acc.mean(),perfect=float((per==1).mean()),failed=float((per==0).mean()),
        tie=float((acc==.5).mean()),nll=float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()),
        brier=np.mean((p-y)**2),confident_wrong=float(((acc==0)&(abs(p-.5)>=.4)).mean()))


def run(seed):
    lib,ordinary = memory(seed)
    features,meta,shuffled = episodes(seed,lib)
    record = dict(library=lib,ordinary=ordinary,shuffled=shuffled,conditions={})
    arrays = meta.copy()
    for error in (0.,.15):
        for k in SHOTS:
            case = f'{error}_{k}'
            support = meta['truth'][:,:k]*np.where(meta['corruption'][:,:k]<error,-1,1)
            y = (meta['truth'][:,8:]>0).astype(float)
            streams = {kind:logits(v,support) for kind,v in features.items() if kind!='unrelated'}
            real = streams['cold'][0]
            results = {}
            calibrations = {}
            # Only correctly specified calibration tasks determine the mixer.
            for kind in ('named','unknown'):
                calibrations[kind] = mix(real,streams[kind][0],y,meta['role'])
            for kind,(z,counts) in streams.items():
                arrays[case+'_'+kind] = z[CAL:].astype(np.float32)
                results[kind] = {**assess(1/(1+np.exp(-z[CAL:])),y[CAL:]),
                     'unique':float((counts[CAL:]==1).mean()),
                     'mean_compatible':float(counts[CAL:].mean())}
                if kind=='cold':
                    continue
                m = calibrations['named' if kind in ('named','misnamed') else 'unknown']
                mixed = apply_kantorovich_mixer(m,real[CAL:],z[CAL:]).reshape(TEST,Q)
                if k==0:
                    mixed.fill(.5)
                results[kind+'_rp'] = assess(mixed,y[CAL:])
            u = meta['unrelated']
            noisy = u[:,:k]*np.where(meta['corruption'][:,:k]<error,-1,1)
            prior,_ = logits(features['unrelated'],noisy)
            local,_ = logits(features['cold'],noisy)
            bad = apply_kantorovich_mixer(calibrations['named'],local[CAL:],prior[CAL:]).reshape(TEST,Q)
            if k==0:
                bad.fill(.5)
            results['unrelated_rp'] = assess(bad,u[CAL:,8:]>0)
            arrays[case+'_unrelated'] = bad.astype(np.float32)
            record['conditions'][case] = dict(metrics=results,
                mix={kind:asdict(m) for kind,m in calibrations.items()})
    np.savez_compressed(OUT/f'transfer_{seed}.npz',**arrays)
    return record


def aggregate(runs):
    combined = {}
    for case,ex in runs[0]['conditions'].items():
        out = {}
        for arm,values in ex['metrics'].items():
            out[arm] = {k:np.mean([r['conditions'][case]['metrics'][arm][k] for r in runs])
                        for k in values}
        out['alpha'] = {kind:np.mean([r['conditions'][case]['mix'][kind]['alpha_star'] for r in runs])
                        for kind in ('named','unknown')}
        combined[case] = out
    return combined


if __name__=='__main__':
    records = [run(s) for s in SEEDS]
    out = aggregate(records)
    print('ordinary extraction matches',sum(r['library']==r['ordinary'] for r in records))
    for case,row in out.items():
        print(case,' '.join(f'{k} {v["acc"]:.3f}' for k,v in row.items() if k!='alpha'),row['alpha'])
    (OUT/'transfer.json').write_text(json.dumps(dict(mean=out,seeds=records),indent=1,allow_nan=False)+'\n')
