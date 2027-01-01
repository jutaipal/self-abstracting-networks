"""Reproduce the one-shot experiments using the repaired symbolic adapter.

Translate SC terms before composing them. Freeze the calibration decisions
before scoring. The original numerical files are read-only references.
"""
from collections import defaultdict
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np

from compare import average, direct, metrics, paired
from infer import compose, features, fit_red, mix, observe, posteriors, promote
from memory import discover, terms
from sources import plan, demonstrations
from strict import fresh, FLAT
from terrain import coefficients, experiments, nested_truth, oracle, trials, weights, witnesses
from run import MODES

REF = Path('results')
OUT = REF/'adapter'
CHANNEL = {'bit':'bit', 'clipped':'clip'}


def save(name, data):
    content = json.dumps(data, allow_nan=False, separators=(',',':')).encode()+b'\n'
    if name.endswith('.gz'):
        content = gzip.compress(content, mtime=0)
    (OUT/name).write_bytes(content)


def stages():
    yield 'bank', list(plan()), 'direct.json', 'red.json', 4
    # -10x may need one more primitive application than the first source bank.
    yield 'strict', [(s,a,FLAT) for s,a in fresh()], 'strict_frozen.json', 'strict_frozen.json', 5


def sources(banks, original, max_ops):
    result = {}
    for seed,abc,p in banks:
        obj = discover(demonstrations(seed,abc),seed,max_ops=max_ops)
        learned = [{k:row[k] for k in ('accepted','sc_specs')} for row in obj['evidence']]
        assert learned == original[str(seed)]['learned'] and all(r['accepted'] for r in learned)
        obj['frequency'] = p.tolist()
        result[str(seed)] = obj
    return result


def episode(seed, bank, abc, raw=None):
    t = trials()
    target = coefficients(abc,t)
    spaces = {k:compose(bank, repeat=k=='wide') for k in ('random','wide')}
    grid = np.indices((4,4,4)).reshape(3,-1).T
    assert np.array_equal(features(grid)@target.T,oracle(abc,t,grid))
    assert np.array_equal(direct(bank,grid),np.unique(spaces['random'].outputs(grid).T,axis=0))
    if raw is not None:
        for name,sp in spaces.items():
            # The numeric catalogue sorts by grid values, the adapter by coefficients.
            index = {tuple(k):j for j,k in enumerate(raw[name+'_coeff'])}
            order = [index[tuple(k)] for k in sp.signatures]
            assert len(index)==len(order)==len(set(order))
            np.testing.assert_allclose(raw[name+'_mass'][order],sp.masses,rtol=1.e-14,atol=0)
    pools = experiments(seed)
    for m,name in enumerate(MODES):
        space = spaces['wide' if name=='wide' else 'random']
        inv = {tuple(k):j for j,k in enumerate(space.signatures)}
        ids = np.array([inv[tuple(row)] for row in target])
        truth = np.arange(len(space.signatures))==ids[:,None]
        for rep,pool in enumerate(pools):
            idx = space.active(pool) if name=='active' else 0
            point = pool[idx:idx+1]
            mode = CHANNEL.get(name,'integer')
            pred = observe(space.outputs(point)[0],mode)
            y = observe(oracle(abc,t,point)[0],mode)
            flat,pop = posteriors(pred,space.masses,y)
            assert np.array_equal(pred[ids],y)
            if raw is not None:
                assert idx==raw['choices'][m,rep] and np.array_equal(y,raw['answers'][m,rep])
            yield name,rep,space,ids,truth,flat,pop


def calibrate(banks, memory):
    # Fit the draft's full one-hot quadratic objective independently. Retain
    # only the 2x2 sufficient statistic per bank and observation channel.
    groups = defaultdict(list)
    for s,abc,p in banks:
        w = weights(p,trials())['stable']
        for name,rep,sp,ids,truth,flat,pop in episode(s,memory[str(s)],abc):
            if rep==0:
                groups[name].append((s,[]))
            err = np.stack([flat-truth,pop-truth])
            gram = np.einsum('ijk,ljk,j->il',err,err,w)
            vals,vecs = np.linalg.eigh(gram)
            assert min(vals)>-1.e-10
            root = np.sqrt(np.maximum(vals,0))[:,None]*vecs.T
            np.testing.assert_allclose(root.T@root,gram,atol=1.e-12)
            groups[name][-1][1].append((root[:,0][None,:],root[:,1][None,:],
                                         np.zeros((1,2)),np.ones(1)))
        print('calibration',s,flush=True)
    return {name:fit_red(records) for name,records in groups.items()}


def audit(seed,bank,space,ids,abc):
    points = witnesses(seed)
    oracle_values = nested_truth(abc,trials(),points)
    codes = {}
    for j in np.unique(ids):
        bits,values = promote(space.expressions[j],terms(bank)[0],points)
        for v,y in zip(values,oracle_values,strict=True):
            assert np.all(v[:,None]==y[:,ids==j])
        codes[int(j)] = bits
    return codes


def evaluate(kind,s,abc,p,bank,frozen,refit):
    ref = json.loads((REF/f'{kind}_{s}.json').read_text())
    with np.load(REF/f'{kind}_{s}.npz',allow_pickle=False) as f:
        raw = dict(f)
    regimes = weights(p,trials())
    if kind=='strict':
        regimes = {'uniform':regimes['uniform']}
    rows = defaultdict(list)
    difference = 0.
    for name,rep,space,ids,truth,flat,pop in episode(s,bank,abc,raw):
        if name=='random' and rep==0:
            main_space,main_ids = space,ids
        on = mix(frozen[name],flat,pop)
        independent = mix(refit[name][0],flat,pop)
        streams = dict(off=flat,historical=pop,on=on,one_hot_refit=independent)
        record = {}
        for env,w in regimes.items():
            reference = ref['rows'][name][rep]
            if kind!='strict':
                reference = reference[env]
            row = {arm:metrics(prob,truth,w) for arm,prob in streams.items()}
            for arm in ('off','historical','on'):
                for metric,value in row[arm].items():
                    difference = max(difference,abs(value-reference[arm][metric]))
            record[env] = row
        rows[name].append(record)
    assert difference<1.e-10, (kind,s,difference)
    codes = audit(s,bank,main_space,main_ids,abc)
    assert len(codes)==ref['validated']
    save(f'{s}.json.gz',dict(rows=rows,macro_bits=codes,task_ids=main_ids.tolist()))
    return dict(max_abs_error=difference,validated=len(codes),
                mean={name:average(data) for name,data in rows.items()})


def run():
    from san.hasa.red_plenty import ContinuousKantorovichMixResult
    OUT.mkdir(exist_ok=True)
    result = {}
    for kind,banks,source_file,mixer_file,limit in stages():
        original = json.loads((REF/source_file).read_text())
        data = sources(banks,original.get('banks',original),limit)
        save(kind+'_memory.json',data)
        memory = json.loads((OUT/(kind+'_memory.json')).read_text())
        fixed = json.loads((REF/mixer_file).read_text())['mixers']
        frozen = {k:ContinuousKantorovichMixResult(**v) for k,v in fixed.items()}
        refit = calibrate(banks[:4],memory)
        calibration = {k:dict(frozen=frozen[k].alpha_star,one_hot=mx.to_dict(),
                              gram=gram) for k,(mx,gram) in refit.items()}
        save(kind+'_calibration.json',calibration)
        records = {}
        for s,abc,p in banks[4:]:
            r = evaluate(kind,s,abc,p,memory[str(s)],frozen,refit)
            records[str(s)] = r
            print(kind,s,r['validated'],r['max_abs_error'],flush=True)
        result[kind] = dict(banks=records,calibration=calibration,
                            validated=sum(r['validated'] for r in records.values()),
                            mean=average([r['mean'] for r in records.values()]),
                            max_abs_error=max(r['max_abs_error'] for r in records.values()))
    save('summary.json',result)
    files = sorted(OUT.glob('*.json*'))
    (OUT/'SHA256SUMS').write_text(''.join(
        f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f}\n' for f in files))


if __name__=='__main__':
    run()
