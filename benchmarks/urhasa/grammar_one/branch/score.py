"""Evaluate locked queries. Run from grammar_one with python -m branch.score."""
import hashlib,json
from pathlib import Path
import numpy as np
from san.hasa.red_plenty import ContinuousKantorovichMixResult
from benchmarks.urhasa.compose_one.compare import average,paired
from evaluate import tup,report
from fit import save
from search import Catalogue,Response,choose
from .freeze import OUT,banks
from .design import hypotheses,distribution,design
from .assay import languages,assay
from .single import single


def check():
    for row in (OUT.parent/'FROZEN.sha256').read_text().splitlines():
        h,f = row.split()
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:
            raise ValueError('changed input '+f)


def evaluate(y,prior,ids,mx,perm=None):
    model = Response(y,prior,mx)
    result = {k:report(model.score(ids,k),slice(None)) for k in ('off','on')}
    if perm is not None:
        # Exchange entire trajectories, not individual scalar values within them.
        h = model.groups[ids[perm]]
        for arm in ('off','on'):
            p = model.weights[arm]
            groups = model.groups
            hi = np.zeros(len(model.size))
            np.maximum.at(hi,groups,p)
            top = (p>0)&(abs(p-hi[groups])<1.e-12)
            n = np.bincount(groups,weights=top)
            result[arm]['permuted'] = float(((groups[ids]==h)*top[ids]/np.maximum(1,n[h])).mean())
    return result


def one_world(s,w,abc,cat,obs,pools,mix,raw):
    history = list(map(tup,obs['aliases']['final']))
    free,tied,known = hypotheses(cat,obs['grammar'],history)
    plan = design(cat,free,tied,known,pools[0])
    assert json.loads(json.dumps(plan))==obs['plan']
    hyp = dict(free=free,joint=tied)
    truth = languages(cat,s,w)
    tests = assay(cat,abc,hyp,known,pools[0],plan,truth)
    # Program sets remain hidden until after planning. Distinguish syntax and semantics.
    weights = {k:distribution(cat,v) for k,v in hyp.items()}
    line = np.arange(cat.count)
    seen = np.isin(line,known)
    unique = np.array([v*(~seen) for v in weights.values()])
    full_ids = {name:np.unique(cat.codes[valid&(cat.sizes==3)]) for name,valid in truth.items()}
    for ids in full_ids.values():
        assert not np.any(seen[ids])
    strict = single(cat,unique,pools[1:],[full_ids['free'],full_ids['joint']],mix['active'])
    held = {name:ids[ids!=plan['function']] for name,ids in full_ids.items()}
    assert all(plan['function'] not in ids for ids in held.values())
    # Same inputs across all arms. Exclude the tested function, including aliases.
    base = weights['free'].copy()
    base[plan['function']] = 0.
    positions = [choose(cat,base,pool) for pool in pools[1:]]
    bank = f'{s}_{w}_'
    raw[bank+'chosen'] = np.array(positions)
    raw[bank+'coeff'] = cat.coeff[full_ids['free']]
    raw[bank+'free_ids'] = full_ids['free']
    raw[bank+'known'] = known
    raw[bank+'probe'] = np.array([plan['function']])
    rows = {}
    for k,name in enumerate(('free','joint')):
        ids = held[name]
        perm = np.random.default_rng([s,w,39,k]).permutation(len(ids))
        raw[bank+name+'_perm'] = perm
        raw[bank+name+'_ids'] = ids
        # Store the two actually used inputs in each pool (random, chosen).
        actual = np.stack([pool[[0,j]] for pool,j in zip(pools[1:],positions)])
        raw[bank+name+'_answers'] = cat.predict(actual.reshape(-1,3),ids).reshape(4,2,-1)
        prior = weights[tests[name]['choices'][0]].copy()
        prior[plan['function']] = 0.
        oracle = distribution(cat,truth[name].astype(float))
        oracle[plan['function']] = 0.
        modes = {}
        for mode in ('random','active'):
            trials=[]
            for i,pool in enumerate(pools[1:]):
                pos = positions[i] if mode=='active' else 0
                y = cat.predict(pool[pos:pos+1])[0]
                mx = mix[mode]
                trials.append(dict(before=evaluate(y,base,ids,mx),after=evaluate(y,prior,ids,mx,perm),
                    novel=evaluate(y,prior*(~seen),ids,mx),
                    oracle=report(Response(y,oracle).score(ids,'off'),slice(None))))
            modes[mode]=dict(pools=trials,mean=average(trials))
        rows[name] = dict(n=len(ids),modes=modes)
    means = dict(assay=average([tests[k]['methods'] for k in rows]),
        syntax=average([tests[k]['transfer'] for k in rows]),
        partial=average([tests[k]['transfer'] for k in ('partial0','partial1')]),
        single=dict(ceiling=strict['ceiling'],**strict['mean']),
        tasks={m:average([v['modes'][m]['mean'] for v in rows.values()]) for m in ('random','active')})
    return dict(s=s,w=w,abc=abc.tolist(),assay=tests,strict=strict,targets=rows,mean=means)


def run(group):
    check()
    frozen = json.loads((OUT/f'{group}_plans.json').read_text())
    cal = json.loads(Path('results/calibration.json').read_text())
    mix = {k:ContinuousKantorovichMixResult(**v['mix']) for k,v in cal['modes'].items()}
    worlds,raw,blocks = [],{},[]
    with np.load(OUT/f'{group}_history.npz') as past:
        for s,abc in banks(group):
            bundle = frozen[str(s)]
            cat = Catalogue(bundle['source'],3)
            for w,row in enumerate(bundle['worlds']):
                worlds.append(one_world(s,w,abc,cat,row,past[f'{s}_{w}_pools'],mix,raw))
            blocks.append(average([r['mean'] for r in worlds[-2:]]))
            print(s,blocks[-1]['assay']['active']['correct'],blocks[-1]['syntax']['exact'],flush=True)
    contrast = paired(np.array([b['assay']['active']['correct']-b['assay']['random']['correct']
                                for b in blocks]))
    save(OUT/f'{group}_scores.json',dict(worlds=worlds,means=average(blocks),blocks=blocks,primary=contrast))
    np.savez_compressed(OUT/f'{group}_targets.npz',**raw)


if __name__=='__main__':
    for group in ('primary','replica'):
        run(group)
