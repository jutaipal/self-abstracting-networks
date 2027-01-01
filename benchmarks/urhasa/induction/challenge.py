"""Independent exploratory checker. Numerical meanings appear only on the scorer side."""
import json
from itertools import product

import numpy as np

from world import ASK, SEEDS, answer_extra, code, dataset, target, swap
from score import frozen, DEST
from discriminate import propose
from san.hasa.urhasa.induction import induce, suggest


def prepare(s):
    pairs = dataset(s,'train',3)
    extra = {(q['token'],)*n for q in suggest(pairs) for n in (q['n']-1,q['n'])}
    pairs += answer_extra(s,3,extra)
    m = frozen(s,3)
    choice = propose(m,pairs)
    report = dict(choice=choice)
    models = dict(before=m)
    for kind in ('selected','matched'):
        words = choice[kind][2:4]
        addition = answer_extra(s,3,words)
        assert set(x for x,y in pairs).isdisjoint(x for x,y in addition)
        learner,status = induce(pairs+addition)
        assert status=='ok'
        models[kind] = learner
        report[kind] = dict(program=learner.describe(),n=len(addition))
    return models,report


def challenge(s,models):
    t,d,l,b = code(s,3)
    rng = np.random.default_rng([s,741])
    out = []
    for i in range(18,27):
        for j in range(i,27):
            a = ''.join(rng.permutation(list('X'*i+'Y'*j+'Z'*(55-i-j))))
            for raw in (a,swap(a)):
                for q in ('EB','FC'):
                    x = tuple(t[k] for k in q+raw)
                    y = target(q,raw.count('X'),raw.count('Y'),d,l,b)
                    out.append([raw,q,y,*[m.predict(x) for m in models.values()]])
    return out


if __name__=='__main__':
    ready = {s:prepare(s) for s in SEEDS}
    for s,(models,r) in ready.items():
        rows = challenge(s,models)
        r['test'] = rows
        r['order'] = list(models)
        r['counts'] = {name:dict(accurate=sum(z[2]==z[k] for z in rows),
                                 abstain=sum(z[k] is None for z in rows),
                                 n=len(rows),readouts=len(models[name].outputs))
                       for k,name in enumerate(models,start=3)}
        (DEST/f'{s}_challenge.json').write_text(json.dumps(r,indent=1)+'\n')
        print(s,r['choice']['selected'][:2],r['counts'])
