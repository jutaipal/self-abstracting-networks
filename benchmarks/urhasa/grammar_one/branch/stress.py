"""Preregistered stress test after discovering the diagonal ambiguity."""
from itertools import combinations
from collections import defaultdict
import json
import numpy as np

import data
from fit import save
from evaluate import tup
from induce import source,events,context,token
from replicate import replication
from search import Catalogue
from .design import hypotheses,design,identify
from .freeze import OUT,banks,fit
from .assay import languages,sensor,transfer


def stress_banks():
    used = set()
    for group in (data.banks(),replication(),banks('primary'),banks('replica')):
        for s,abc in group:
            used.update(tuple(sorted((a*c,b*c))) for a,b,c in abc)
    pool = defaultdict(list)
    for a,b in combinations(range(-16,17),2):
        if a*b and a!=-b and (a,b) not in used:
            pool[a+b].append([a,b])
    rng = np.random.default_rng(85500)
    totals = [t for t,pairs in pool.items() if len(pairs)>=2]
    for s in range(85501,85509):
        ops = []
        for _ in range(2):
            key = int(rng.choice(totals))
            rng.shuffle(pool[key])
            c = int(rng.choice([-1,1]))
            for _ in range(2):
                a,b = pool[key].pop()
                assert (a,b) not in used
                used.add((a,b))
                if rng.integers(2):
                    a,b = b,a
                ops.append([a*c,b*c,c])
            if len(pool[key])<2:
                totals.remove(key)
        rng.shuffle(ops)
        yield s,np.array(ops)


def necessary(cat,known,grammar,free):
    # Multiple old observations may have identical functions. Do not choose
    # a favourite syntax or require all possible parses to co-exist.
    def uses(t):
        return {(context(path,grammar['order']),token(v)) for path,v in events(t)}
    edges = set()
    count = 0
    for c in known:
        ix = np.flatnonzero(cat.codes==c)
        ix = ix[cat.sizes[ix]==min(cat.sizes[ix])]
        count += int(len(ix)>1)
        edges.update(set.intersection(*(uses(cat.trees[j]) for j in ix)))
    mask = np.zeros(len(free),bool)
    for j in np.flatnonzero(free):
        mask[j] = edges.issuperset(uses(cat.trees[j]))
    return mask,dict(ambiguous=count,edges=sorted(edges))


def decisions(cat,abc,truth,free,tied,plan,mask):
    if plan['status']!='ask':
        return dict(asked=False,correct=0.,wrong=0.,unresolved=1.,exact=0.)
    j = plan['index']
    answers = {}
    for k,world in truth.items():
        z = sensor(abc,cat.trees[j],np.array([plan['input']]),world[j])
        choices = [identify(plan['free'],False,plan['blocked'],v) for v in z]
        assert len(set(choices))==1 and choices[0] in ('free','joint')
        prediction = free if choices[0]=='free' else tied
        answers[k]=dict(choice=choices[0],values=z,language=transfer(prediction*mask,world,cat,plan))
    ok = sum(answers[k]['choice']==k for k in ('free','joint'))/2
    exact = sum(answers[k]['language']['exact'] for k in ('free','joint'))/2
    return dict(asked=True,answers=answers,correct=ok,wrong=1-ok,unresolved=0.,exact=exact)


def run(group):
    regular = group!='stress'
    if regular:
        plans = json.loads((OUT/f'{group}_plans.json').read_text())
    worlds,obs,material = [],{},{}
    for s,abc in banks(group) if regular else stress_banks():
        bank = plans[str(s)]['source'] if regular else source(data.fit_inputs(s,abc),s)
        cat = Catalogue(bank,3)
        for w in (0,1):
            pool = data.pools(s,w)[0]
            if regular:
                rec = plans[str(s)]['worlds'][w]
            else:
                x,y,_,_ = data.past(s,w,abc)
                rec = fit(bank,cat,x,y,pool)
                obs[f'{s}_{w}'] = dict(source=bank,fit=rec,abc=abc.tolist())
                material.update({f'{s}_{w}_{k}':a for k,a in dict(x=x,y=y,pool=pool).items()})
            expr = [tup(t) if type(t) is list else t for t in rec['aliases']['final']]
            free,tied,known = hypotheses(cat,rec['grammar'],expr)
            mask,details = necessary(cat,known,rec['grammar'],free)
            guarded = design(cat,free*mask,tied*mask,known,pool)
            # Reveal legal programs only after both questions have been chosen.
            truth = languages(cat,s,w)
            orig = decisions(cat,abc,truth,free,tied,rec['plan'],np.ones_like(mask))
            safe = decisions(cat,abc,truth,free,tied,guarded,mask)
            worlds.append(dict(s=s,w=w,evidence=details,first=orig,guard=safe,request=guarded))
    if not regular:
        save(OUT/'stress_plans.json',obs)
        np.savez_compressed(OUT/'stress_history.npz',**material)
    summary = {m:{k:float(np.mean([v[m][k] for v in worlds]))
                  for k in ('correct','wrong','unresolved','exact')} for m in ('first','guard')}
    print(group,summary,flush=True)
    save(OUT/f'{group}_guard.json',dict(worlds=worlds,summary=summary))


if __name__=='__main__':
    for group in ('primary','replica','stress'):
        run(group)
