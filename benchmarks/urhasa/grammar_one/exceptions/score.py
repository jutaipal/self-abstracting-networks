"""Post-freeze scoring only. The learner receives no panel catalogue, support or labels."""
import json
from itertools import combinations
from collections import Counter
import numpy as np
from fit import save
from incomplete.prepare import Replay
from incomplete.space import PAIR,offsets,ARR,ORDER
from .rules import OUT,fit,extend,features


def read(name):
    return json.loads((OUT/(name+'.json')).read_text())


def original():
    sensor=Replay()
    return np.array([[sensor.read(i,j) for j in range(12)] for i in range(22)])


def packed(x):
    return x.reshape(len(x),-1)@(1<<np.arange(x[0].size))


def count_pairs(x):
    return sum(int(np.all(x[:,offsets(3,p)]>=0,axis=1).sum()) for p in combinations(range(3),2))


def canonical_pairs(full):
    both=PAIR[packed(full)]
    return np.minimum(both[:,[0,1,3]],both[:,[2,4,5]])


def score():
    locked=read('locked')['experiments']
    actual=original()
    # The independent truth uses the simulator only after the policy freeze.
    from sharing.check_blind import hidden
    target=sorted(sum((b[g[j]] ^ int(i>=0 and g[i]==g[j]))<<(5*j+i+1)
                      for j in range(4) for i in [-1,0,1,2,3]) for g,b in hidden(4))
    def assess(clauses):
        small,pred=extend(tuple(clauses))
        overlap=int(np.isin(target,pred).sum())
        return dict(triples=len(small),four=len(pred),missed=len(target)-overlap,extra=len(pred)-overlap,
                    exact=len(pred)==len(target)==overlap)
    pairs=canonical_pairs(actual)
    trials={}
    for s,record in locked.items():
        start=np.array(record['visible'])
        rng=np.random.default_rng([int(s),89])
        result=trials[s]={}
        for arm in ('off','on','random'):
            x=start.copy()
            scores=[]
            for step in record[arm]['path']:
                assert not count_pairs(x)
                scores.append(assess(step['clauses']))
                for i,j,integer,v in step['reads']:
                    assert x[i,j]==-1 and actual[i,j]==v
                    x[i,j]=v
            last_fail=max([k for k,r in enumerate(scores) if not r['exact']],default=-1)
            result[arm]=dict(stages=scores,stable=132+22*(last_fail+1) if last_fail<4 else None)
        result['ablations']={}
        for k in np.unique(pairs):
            keep=(pairs!=k).all(axis=1)
            # Drop whole schedules. Training indices, removed pair labels
            # and knowledge of the missing pattern never reach fit().
            cut=x[keep]
            c=fit(cut)
            result['ablations'][str(k)]=dict(n=len(cut),clauses=c.tolist(),**assess(c))
        null=actual.reshape(-1,3,4).copy()
        for r in null:
            r[:,1:]=r[:,1:][:,rng.permutation(3)]
        shuffled=np.where(x<0,-1,null.reshape(-1,12))
        result['null']=assess(fit(shuffled))
        no_self=x.copy()
        no_self[:,[1,6,11]]=-1
        result['no_self']=assess(fit(no_self))
    for arm in ('off','on','random'):
        print(arm,[(sum(v[arm]['stages'][k]['exact'] for v in trials.values()),
               round(np.mean([v[arm]['stages'][k]['missed'] for v in trials.values()]),2),
               round(np.mean([v[arm]['stages'][k]['extra'] for v in trials.values()]),2)) for k in range(5)])
    for k in np.unique(pairs):
        print('excluded',k,Counter(tuple(v['ablations'][str(k)][name] for name in ('n','missed','extra'))
                                    for v in trials.values()))
    for arm in ('null','no_self'):
        print(arm,sum(v[arm]['exact'] for v in trials.values()),np.mean([v[arm]['four'] for v in trials.values()]))
    # Use the first prespecified bank, independently of its performance.
    rules=locked['86201']['off']['path'][-1]['clauses']
    t,p=extend(tuple(rules))
    print('selected',len(rules),len(t),len(p))
    save(OUT/'evaluation.json',dict(target=target,experiments=trials))
    save(OUT/'model.json',dict(clauses=rules,triples=t.tolist(),tables=p.tolist()))


if __name__=='__main__':
    score()
