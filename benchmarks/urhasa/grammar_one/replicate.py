"""Post-freeze alias search, role of short formulas, and replication."""
from itertools import combinations
import json
import numpy as np

import data
from induce import infer, parse, source,score_tree
from search import Catalogue,choose,Response
from benchmarks.urhasa.compose_one.compare import average
from fit import OUT,save
from evaluate import tup,report,edge_counts
from san.hasa.red_plenty import ContinuousKantorovichMixResult


def replication():
    pool = [(a,b) for a,b in combinations(range(-10,11),2) if a*b and a!=-b and max(abs(a),abs(b))>8]
    rng = np.random.default_rng(85200)
    rng.shuffle(pool)
    for s in range(85201,85209):
        q = np.array([pool.pop() for _ in range(4)])
        for row in q:
            rng.shuffle(row)
        yield s,np.column_stack([q,np.ones(4,dtype=int)])*rng.choice([-1,1],(4,1))


def price(model):
    return min(item['bits'] for item in model['costs'])


def revise(cat,initial):
    expr = list(initial)
    grammar = infer(expr,cat.lang,3)
    ids = np.array([cat.by_term[t] for t in expr])
    alternatives = {}
    for c in np.unique(ids):
        idx = np.flatnonzero(cat.codes==c)
        idx = idx[cat.sizes[idx]==min(cat.sizes[idx])]
        if len(idx)>1:
            alternatives[int(c)] = idx
    changes = []
    for _ in range(8):
        before = price(grammar)
        for c,options in alternatives.items():
            for j in options:
                trial = [cat.trees[j] if key==c else t for t,key in zip(expr,ids)]
                option = infer(trial,cat.lang,3)
                if price(option)<price(grammar):
                    changes.append([c,int(j),price(grammar),price(option)])
                    expr,grammar = trial,option
        if price(grammar)==before:
            break
    assert np.array_equal(ids,[cat.by_term[t] for t in expr])
    return grammar,dict(n_ambiguous=len(alternatives),changes=changes,final=expr)


def question_scores(cat,prior,selected,targets,mx):
    output = cat.predict(selected)[0]
    model = Response(output,prior,mx)
    return {arm:report(model.score(targets,arm),slice(None)) for arm in ['off','on']}


def run_world(s,w,abc,cat,bank,ref,cal):
    x,y,_,_ = data.past(s,w,abc)
    expr,trace = parse(bank,x,y)
    first = infer(expr,cat.lang,3)
    if ref is not None:
        assert expr==list(map(tup,ref['expr'])) and first==ref['full']
    revised,info = revise(cat,expr)
    # Only here consult the hidden expression generator.
    rules = data.laws(s)[w]
    legal = data.legal(rules,3)
    allowed = {cat.index[t] for t in legal}
    chains = {cat.by_term[t] for t in legal if not all(type(c) is tuple for c in t[1:])}
    targets = np.unique([cat.by_term[t] for t in legal])
    forks = np.array(sorted(set(targets)-chains),int)
    assert len(forks)>0
    for calls in (1,2):
        assert not any(all(type(c) is tuple for c in t[1:]) for t in data.legal(rules,calls))
    known = np.unique([cat.by_term[t] for t in expr])
    assert not set(targets)&set(known)
    shapes = {}
    priors = {}
    for name,g in [('first',first),('revised',revised)]:
        raw,q = cat.grammar(g)
        found = set(np.flatnonzero((raw>0)&(cat.sizes==3)))
        off = set(cat.codes[list(found)])-set(targets)
        shapes[name] = dict(cost=price(g),extra=len(found-allowed),missing=len(allowed-found),
                           exact=found==allowed,extra_functions=len(off),
                           missing_functions=int((q[targets]==0).sum()),
                           false_forks=int((q[forks]>0).sum()),edges=edge_counts(rules,g))
        priors[name] = q
    prior = priors['first']
    priors['unseen'] = prior.copy()
    priors['unseen'][known] = 0
    priors['size_oracle'] = prior*(cat.sizes[cat.first]==3)
    scores = {'random':[],'active':[]}
    for pool in data.pools(s,w):
        idx = choose(cat,prior,pool)
        for mode,pos in [('random',0),('active',idx)]:
            point = pool[pos:pos+1]
            assert np.array_equal(cat.predict(point,[cat.by_term[t] for t in legal]).ravel(),
                                  data.oracle(abc,legal,point).ravel())
            metrics = {k:question_scores(cat,q,point,targets,cal[mode]) for k,q in priors.items()}
            metrics['fork_only'] = question_scores(cat,prior,point,forks,cal[mode])
            scores[mode].append(metrics)
    return dict(s=s,w=w,abc=abc.tolist(),initial=first,revised=revised,alias=info,
                shapes=shapes,targets=len(targets),forks=len(forks),scores=scores,
                mean={m:average(rows) for m,rows in scores.items()})


def run():
    learned = json.loads((OUT/'fit.json').read_text())
    frozen = json.loads((OUT/'calibration.json').read_text())
    cal = {k:ContinuousKantorovichMixResult(**v['mix']) for k,v in frozen['modes'].items()}
    results = {}
    for group,items in [('original',[(s,a) for s,a in data.banks() if s in data.TEST]),
                        ('fresh',list(replication()))]:
        all_worlds = []
        for s,abc in items:
            ref = learned.get(str(s))
            bank = ref['source'] if ref else source(data.fit_inputs(s,abc),s)
            cat = Catalogue(bank,3)
            for w in range(2):
                world = run_world(s,w,abc,cat,bank,None if not ref else ref['worlds'][w],cal)
                all_worlds.append(world)
            print(group,s,[(d['shapes']['first']['exact'],d['shapes']['revised']['exact'])
                           for d in all_worlds[-2:]],flush=True)
        result = dict(worlds=all_worlds,mean=average([v['mean'] for v in all_worlds]))
        save(OUT/f'follow_{group}.json',result)
        results[group] = result['mean']
    return results


if __name__=='__main__':
    run()
