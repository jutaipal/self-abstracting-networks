"""Exhaustively score possible tasks after the per-answer distributions freeze."""
import hashlib
import sys
from pathlib import Path
import json

import numpy as np

from san.hasa.red_plenty import fit_kantorovich_continuous_mixer,ContinuousKantorovichMixResult
from tables import Library,Partition,compose,design,GRID
from writer_audit import compile_all,executable
from compare import paired,average,direct
from sources import CAL,TEST,plan
from terrain import trials,oracle,coefficients,weights,witnesses,nested_truth,experiments

OUT = Path('results')
MODES = ('random','active','clipped','bit','wide')


def dump(path,record):
    path.write_text(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')


def choices(seed,bank,p,mixers=None):
    spaces = {'random':compose(bank,p),'wide':compose(bank,p,'wide')}
    for mode in MODES:
        space = spaces['wide' if mode=='wide' else 'random']
        for rep,pool in enumerate(experiments(seed)):
            idx = space.select(pool) if mode=='active' else 0
            x = pool[idx]
            mx = None if mixers is None else mixers[mode]
            yield mode,space,rep,idx,x,Partition(space.outputs(x,mode),space.mass,mx)


def lookup(space,co):
    h = {tuple(row):j for j,row in enumerate(space.coeff)}
    return np.array([h.get(tuple(row),-1) for row in co])


def label(abc,x,mode):
    y = oracle(abc,trials(),x[None,:])[0]
    if mode=='bit':
        return np.asarray(y>0,dtype=int)
    if mode=='clipped':
        return np.clip(y,-128,127)
    return y


def calibrate(banks):
    # Weight each distinct answer by its probability. For the squared loss
    # the conditional class mean is sufficient up to an additive constant.
    chunks = {mode:[] for mode in MODES}
    for s,abc,p in plan():
        if s not in CAL:
            continue
        t = trials()
        co,w = coefficients(abc,t),weights(p,t)['stable']
        for mode,space,rep,idx,x,part in choices(s,banks[str(s)],p):
            ids = lookup(space,co)
            assert min(ids)>=0 and np.array_equal(part.values[ids],label(abc,x,mode))
            joint = np.bincount(ids,weights=w,minlength=len(space.coeff))
            scale = np.bincount(part.groups,weights=joint)[part.groups]
            target = joint/np.maximum(scale,1.e-30)
            factor = np.sqrt(scale*len(joint))
            chunks[mode].append((part.flat*factor,part.pop*factor,target*factor,
                                np.full(len(joint),s)))
    out = {}
    for mode,rows in chunks.items():
        a,b,y,group = map(np.concatenate,zip(*rows))
        mx = fit_kantorovich_continuous_mixer(a,b,y,groups=group)
        out[mode] = mx.to_dict()
        print(mode,mx.alpha_star)
    return out


def stats(part,y,ids,method):
    # Score each possible single answer by table lookup. No fit here.
    keys,ix = np.unique(part.values,return_index=True)
    bins = np.searchsorted(keys,y)
    edge = np.minimum(bins,len(keys)-1)
    valid = keys[edge]==y
    g = part.groups
    n = np.where(valid,part.sizes[edge],0)
    probs = part.weights[method]
    peak = np.zeros(len(keys))
    np.maximum.at(peak,g,probs)
    top = abs(peak[g]-probs)<1.e-12
    ties = np.bincount(g,weights=top)
    fits = (ids>=0)&(part.values[ids]==y)
    hit = np.where(fits,probs[ids],0.)
    correct = fits*top[ids]/ties[edge]
    brier = np.where(valid,np.bincount(g,weights=probs**2)[edge],1.)+1-2*hit
    entropy = np.bincount(g,weights=-probs*np.log2(probs))[edge]*valid
    return dict(exact=correct,unique=(n==1)&fits,wrong_unique=(n==1)&~fits,
                ambiguous=n>1,empty=n==0,confident_error=valid*(peak[edge]>=.9)*(1-correct),
                candidates=n,truth_mass=hit,brier=brier,bits=-np.log2(np.maximum(hit,1.e-12)),
                entropy=entropy)


def reduce(row,w):
    return {k:float(w@v) for k,v in row.items()}


def compile_check(bank,space,abc,s):
    lang,rules,cost = compile_all(bank,space)
    inputs = witnesses(s)
    t = trials()
    targets = coefficients(abc,t)
    ids = lookup(space,targets)
    assert min(ids)>=0 and np.all(abs(targets[:,13])==1)
    truth = nested_truth(abc,t,inputs)
    library = {}
    for j in range(len(rules)):
        key = np.flatnonzero(ids==j)
        if not len(key):
            continue
        code,replay = executable(lang,rules[j])
        for y,v in zip(truth,replay(inputs),strict=True):
            assert np.all(y[:,key]==v[:,None])
        library[j] = [rules[j],code]
    return dict(validated=len(library),programs=library,writer_attempts=cost)


def evaluate(s,abc,p,bank,other,q,mixers):
    t = trials()
    co,weights_by_env = coefficients(abc,t),weights(p,t)
    w0 = weights_by_env['uniform']
    raw = dict(pool=experiments(s),witness=witnesses(s),tasks=t,targets=co,
               coeff_source=abc,freq=p,**weights_by_env)
    meta = dict(rows={k:[] for k in MODES},spaces={})
    ctrl = {'retrieval':compose(bank,p,'retrieval'),'unrelated':compose(other,q)}
    perm = np.random.default_rng([s,33]).permutation(len(t))
    raw['perm'] = perm
    for key,c in ctrl.items():
        assert max(lookup(c,co))<0
        raw[key] = c.coeff
    raw['choices'] = np.zeros((len(MODES),8),int)
    raw['answers'] = np.zeros((len(MODES),8,len(t)),int)
    for mode,space,rep,idx,x,part in choices(s,bank,p,mixers):
        if not rep and mode in ('random','wide'):
            raw[mode+'_coeff'] = space.coeff
            raw[mode+'_mass'] = space.mass
            meta['spaces'][mode] = [len(space.coeff),sum(map(len,space.paths))]
            if mode=='random':
                base = space
                meta['paths'] = space.paths
                assert np.array_equal(direct(bank,GRID),space.coeff@design(GRID).T)
        ids = lookup(space,co)
        y = label(abc,x,mode)
        assert min(ids)>=0 and np.array_equal(part.values[ids],y)
        raw['choices'][MODES.index(mode),rep] = idx
        raw['answers'][MODES.index(mode),rep] = y
        metrics = {m:stats(part,y,ids,m) for m in part.weights}
        record = {env:{m:reduce(v,w) for m,v in metrics.items()}
                  for env,w in weights_by_env.items()}
        if mode=='random':
            assert np.isclose(record['stable']['off']['exact'],bank['exact'][rep])
            assert np.isclose(record['stable']['off']['unique'],bank['unique'][rep])
        if mode in ('random','active'):
            absent = np.full(len(ids),-1)
            stress = {}
            for m in ('on','off'):
                stress['permuted_'+m] = reduce(stats(part,y[perm],ids,m),w0)
                stress['out_'+m] = reduce(stats(part,y+1,absent,m),w0)
            for k,c in ctrl.items():
                fake = Partition(c.outputs(x,mode),c.mass)
                stress[k] = reduce(stats(fake,y,absent,'off'),w0)
            record['stress'] = stress
        meta['rows'][mode].append(record)
    meta.update(compile_check(bank,base,abc,s))
    return meta,raw


def score(banks,mixers):
    scores = {}
    used = set()
    q = next(plan())[2]
    for s,abc,p in plan():
        co = coefficients(abc,trials())
        keys = set(map(tuple,co*co[:,13:14]))
        assert not keys&used
        used |= keys
        if s not in TEST:
            continue
        meta,raw = evaluate(s,abc,p,banks[str(s)],banks[str(CAL[0])],q,mixers)
        dump(OUT/f'bank_{s}.json',meta)
        np.savez_compressed(OUT/f'bank_{s}.npz',**raw)
        scores[str(s)] = {k:average(v) for k,v in meta['rows'].items()}
        print(s,meta['validated'],scores[str(s)]['random']['stable']['on']['exact'],flush=True)
    contrasts = {}
    for name in MODES:
        for regime in ('stable','uniform','reversed'):
            a = [row[name][regime] for row in scores.values()]
            for method in ('off','historical'):
                for metric in ('exact','brier'):
                    key = '_'.join([name,regime,method,metric])
                    contrasts[key] = paired(np.array([v['on'][metric]-v[method][metric] for v in a]))
    return dict(banks=scores,mean=average(list(scores.values())),on_minus=contrasts)


if __name__=='__main__':
    src,path = OUT/'direct.json',OUT/'red.json'
    banks = json.loads(src.read_text())
    frozen = hashlib.sha256(src.read_bytes()).hexdigest()
    if sys.argv[1:] == ['calibrate']:
        dump(path,dict(cal=CAL,source=frozen,mixers=calibrate(banks)))
    elif sys.argv[1:] == ['score']:
        r = json.loads(path.read_text())
        assert tuple(r['cal'])==CAL and r['source']==frozen
        mx = {k:ContinuousKantorovichMixResult(**v) for k,v in r['mixers'].items()}
        dump(OUT/'results.json',score(banks,mx))
    else:
        raise SystemExit('specify calibrate or score')
