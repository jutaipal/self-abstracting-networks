"""Read-only evaluation of frozen grammars. Hidden programs stay on this side."""
import json
from collections import Counter
import numpy as np
from san.hasa.urhasa import Language,Op
from san.hasa.urhasa.abstract import Code,Program
from san.hasa.urhasa.terms import evaluate,extend,ports
from san.hasa.red_plenty import ContinuousKantorovichMixResult
import data
from fit import OUT,save
from calibrate import digest,MODES
from induce import events,token,context,score_tree
from search import Catalogue,Response,choose
from benchmarks.urhasa.compose_one.compare import paired,average


def tup(x):
    return (x[0],*(tup(t) for t in x[1:])) if isinstance(x,list) else x


def close_controls(cat):
    def old(t):
        xs = [x for h,x in events(t) if type(x) is int]
        return len(xs)==len(set(xs))
    allowed = [i for i,t in enumerate(cat.trees) if cat.sizes[i]<=2 and old(t)]
    return {'broad':np.ones(cat.count),
            'previous':np.isin(np.arange(cat.count),cat.codes[allowed]).astype(float)}


def edge_counts(rules,grammar):
    actual = {(f'u{i}.{slot}',token(item)) for i,slots in enumerate(rules)
              for slot,values in enumerate(slots) for item in values}
    found = {(c,v) for c,items in grammar['rules'].items() if c!='start' for v in items}
    return dict(correct=len(actual&found),miss=len(actual-found),extra=len(found-actual),
                equal=bool(actual==found),missing=sorted(actual-found),additional=sorted(found-actual))


def audit(cat,accepted,targets,ids,abc,s,w):
    # Compile one learned witness per covered function, never substituting
    # the hidden expression. Test execution after decoding as a new symbol.
    choice = {}
    for j in np.flatnonzero(accepted):
        choice.setdefault(int(cat.codes[j]),cat.trees[j])
    rng = np.random.default_rng([s,w,18])
    x = rng.integers(12,24,size=(32,4))*rng.choice([-1,1],size=(32,4))
    y = data.oracle(abc,targets,x[:,:3])
    assert np.array_equal(cat.predict(x[:,:3],ids).T,y)
    code = Code(cat.lang)
    api = Language('api',(Op('q',3,lambda *_:None),))
    bits = {}
    for j,c in enumerate(ids):
        if c not in choice:
            continue
        t = choice[c]
        node = ('@0',*range(ports(t)))
        stream = code.encode(Program((t,),(node,)),api)
        p = code.decode(stream,api,cat.lang)
        env = extend(cat.lang,p.definitions)
        assert np.array_equal(evaluate(p.rules[0],x.T,env),y[j])
        a,b,k = abc[0]
        nested = evaluate(('u0',p.rules[0],3),x.T,env)
        assert np.array_equal(nested,a*y[j]+b*x[:,3]+k*y[j]*x[:,3])
        bits[str(int(c))] = stream
    return bits,x


def report(v,ix):
    return {k:float(np.mean(q[ix])) for k,q in v.items()}


def assess(cat,s,w,abc,world,models,mixers,controls):
    rules = data.laws(s)[w]
    old = data.legal(rules,1)+data.legal(rules,2)
    target = data.legal(rules,3)
    short = set(cat.by_term[t] for t in old)
    assert all(data.shape(t) not in set(map(data.shape,old)) for t in target)
    true_idx = {cat.index[t] for t in target}
    correct = cat.ids(data.oracle(abc,target,cat.grid))
    assert np.array_equal(correct,[cat.by_term[t] for t in target])
    ids,indices = np.unique(correct,return_index=True)
    assert not short.intersection(ids)
    targets = [target[i] for i in indices]
    fork = np.array([all(type(c) is tuple for c in t[1:]) for t in targets])
    assert fork.any() and (~fork).any()
    raw,prior = models[w]['full']
    found = set(np.flatnonzero((cat.sizes==3)&(raw>0)))
    set_f = set(cat.codes[list(found)])
    allowed = set(map(int,ids))
    novel = set(cat.by_term[t] for t in target if all(type(c) is tuple for c in t[1:]))
    chains = allowed-set(novel)
    membership = dict(precision=len(found&true_idx)/max(1,len(found)),recall=len(found&true_idx)/len(true_idx),
                      exact=found==true_idx,true=len(true_idx),inferred=len(found),
                      function_precision=len(set_f&allowed)/max(1,len(set_f)),
                      function_recall=len(set_f&allowed)/len(allowed),
                      function_exact=(set_f==allowed),distinct=len(ids),fork=int(fork.sum()),
                      fork_only=len(novel-{cat.by_term[t] for t in target
                                           if not all(type(c) is tuple for c in t[1:])}))
    parsed = list(map(tup,world['expr']))
    _,_,_,original = data.past(s,w,abc)
    assert all(cat.by_term[u]==cat.by_term[t] for u,t in zip(parsed,original,strict=True))
    agreement = sum(a==b for a,b in zip(parsed,original,strict=True))
    bits,witness = audit(cat,raw>0,targets,ids,abc,s,w)
    controls = dict(controls,oracle=np.isin(np.arange(cat.count),list(allowed|short)).astype(float),
                    sparse=models[w]['sparse'][1],swapped=models[1-w]['full'][1],
                    memory=np.isin(np.arange(cat.count),list(short)).astype(float))
    assert not world['permuted']['rules']
    series = {k:[] for k in MODES}
    pools = data.pools(s,w)
    _,_,_,train = data.past(s,w,abc)
    train_x = data.past(s,w,abc)[0]
    assert np.unique(pools.reshape(-1,3),axis=0).shape[0]==512
    assert not set(map(tuple,pools.reshape(-1,3)))&set(map(tuple,train_x))
    questions,truth = [],[]
    perm = np.random.default_rng([s,w,19]).permutation(len(ids))
    for pool in pools:
        best = choose(cat,prior,pool)
        questions.append(best)
        # The same input drives all arms. One answer per new task, no updates.
        inp = pool[[0,best]]
        predictions = cat.predict(inp)
        true_y = data.oracle(abc,targets,inp).T
        assert np.array_equal(predictions[:,ids],true_y)
        truth.append(true_y)
        for mode in MODES:
            vals = predictions[int(mode=='active')]
            if mode=='bit':
                vals = vals>0
            model = Response(vals,prior,mixers[mode])
            row = {}
            for arm in model.weights:
                v = model.score(ids,arm)
                row[arm] = report(v,slice(None))
                if arm in ('off','on'):
                    row[arm+'_fork'] = report(v,fork)
                    row[arm+'_chain'] = report(v,~fork)
            for name,q in controls.items():
                row[name] = report(Response(vals,q).score(ids,'off'),slice(None))
            # Move the entire trajectory of each task to a different program.
            # A score computed from the permuted label can only recover the
            # original function if the two observable answers coincide.
            hit = vals[ids]==vals[ids[perm]]
            for arm in ('off','on'):
                row[arm+'_permuted'] = {'exact':float(np.mean(model.score(ids,arm)['exact']*hit))}
            series[mode].append(row)
    groups = np.array([cat.by_term[t] for t in original])
    rawdata = dict(pool=pools,active=questions,target_ids=ids,target_coeff=cat.coeff[ids],
                   target_fork=fork,truth=truth,perm=perm,old_ids=groups,witness=witness,
                   predicted_ids=np.flatnonzero(prior),mass=prior[prior>0],
                   predicted_coeff=cat.coeff[prior>0],coeff_source=abc)
    np.savez_compressed(OUT/f'test_{s}_{w}.npz',**rawdata)
    info = dict(seed=s,world=w,legal=rules,edges=edge_counts(rules,world['full']),
                syntax_matches=agreement,language=membership,programs=bits,targets=targets,
                rows=series,summary={k:average(v) for k,v in series.items()})
    save(OUT/f'test_{s}_{w}.json',info)
    return info,cat.coeff[ids]


def run():
    cal = json.loads((OUT/'calibration.json').read_text())
    assert cal['fit_sha256']==digest()
    mixers = {k:ContinuousKantorovichMixResult(**v['mix']) for k,v in cal['modes'].items()}
    fit = json.loads((OUT/'fit.json').read_text())
    by_bank,details,prior_keys = {},[],set()
    for s,abc in data.banks():
        bank=fit[str(s)]
        cat = Catalogue(bank['source'],3)
        if s in data.CAL:
            for rules in data.laws(s):
                prior_keys.update(tuple(cat.coeff[cat.by_term[t]]) for t in
                                  data.legal(rules,1)+data.legal(rules,2))
            continue
        controls = close_controls(cat)
        models = [{name:cat.grammar(world[name]) for name in ('full','sparse')}
                  for world in bank['worlds']]
        symbols = [Counter(str(a) for t in data.legal(r,1)+data.legal(r,2)
                           for h,a in events(t)) for r in data.laws(s)]
        assert symbols[0]==symbols[1]
        summaries,keys = [],set()
        for w in range(2):
            info,v = assess(cat,s,w,abc,bank['worlds'][w],models,mixers,controls)
            summaries.append(info['summary'])
            which = set(map(tuple,v))
            details.append(dict(seed=s,world=w,shared_paired_functions=len(which&keys),
                                prior_bank_overlap=len(which&prior_keys),broad=cat.count,
                                language=info['language'],edges=info['edges'],
                                replay=len(info['programs']),syntax=info['syntax_matches']))
            keys.update(which)
        by_bank[str(s)] = average(summaries)
        prior_keys.update(keys)
        print(s,[q['random']['off']['exact'] for q in summaries],flush=True)
    contrast = {}
    for m in MODES:
        for a,b in [('on','off'),('off','broad'),('off','swapped'),('on','frequency')]:
            diff = np.array([v[m][a]['exact']-v[m][b]['exact'] for v in by_bank.values()])
            contrast[m+'_'+a+'-'+b] = paired(diff)
    return dict(details=details,banks=by_bank,mean=average(list(by_bank.values())),contrasts=contrast)


if __name__=='__main__':
    save(OUT/'summary.json',run())
