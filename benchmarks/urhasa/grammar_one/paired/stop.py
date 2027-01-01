"""A visible stopping condition, a finite-pool bound, and its dependence on pairing."""
from fractions import Fraction
from functools import lru_cache
import numpy as np
from fit import save
from exceptions.rules import fit,EDGES
from exceptions.screen import error
from exceptions.design import contrasts
from .design import read,OUT
from .acquire import BASE,SLOTS,split


def test(observation):
    """Consume only the acquired baseline and two reciprocal responses."""
    y={j:b for _,j,z,b in observation}
    same=[y[i]==y[j] for i,j in ((0,4),(0,8),(4,8))]
    if sum(same)!=1:
        return False
    i,j=EDGES[same.index(True)]
    return y[4*i+j+1]!=y[4*i] and y[4*j+i+1]!=y[4*j]


def early(train,records):
    counts=np.bincount(contrasts(train)[0].ravel(),minlength=2)
    visible=train.tolist()
    steps=[]
    stop=False
    for obs in records:
        row=[-1]*12
        for _,j,z,b in obs[:3]:
            row[j]=b
        freq=[counts[int(row[4*i]==row[4*j])] for i,j in EDGES]
        i,j=EDGES[int(np.argmax(freq))]
        assert obs[3][1]==4*i+j+1 and obs[4][1]==4*j+i+1
        row[obs[3][1]]=obs[3][-1]
        n=4
        if row[4*i]!=obs[3][-1]:
            row[obs[4][1]]=obs[4][-1]
            n=5
            stop=test(obs)
        steps.append(n)
        visible.append(row)
        if stop:
            break
    return dict(stop=bool(stop),steps=steps,cost=sum(steps),clauses=fit(np.array(visible)).tolist())


def oracle(rows):
    # Retrospective finite menu. Each eligible response requires a full
    # two-way pair plus its third baseline, even when predictable.
    bits=np.array([[r[j] for j in SLOTS] for r in rows])
    goal=[]
    for r in rows:
        i,j=next((i,j) for i,j in EDGES if r[4*i]==r[4*j])
        goal.append(sum(1<<SLOTS.index(q) for q in [*BASE,4*i+j+1,4*j+i+1])
                    if r[4*i+j+1]!=r[4*i] and r[4*j+i+1]!=r[4*j] else 0)
    @lru_cache(None)
    def best(live,known):
        positive=[goal[i] for i in live if goal[i]]
        if not positive or (len(positive)==len(live) and all((known&t)==t for t in positive)):
            return 0,0,-1
        options=[]
        for j in range(9):
            if known>>j&1:
                continue
            children=[best(tuple(i for i in live if bits[i,j]==b),known|1<<j) for b in (0,1)]
            options.append((len(live)+sum(v[0] for v in children),1+max(v[1] for v in children),j))
        return min(options)
    root=tuple(range(len(rows)))
    record=[]
    for i in root:
        live,mask,questions=root,0,[]
        while (j:=best(live,mask)[2])>=0:
            live=tuple(h for h in live if bits[h,j]==bits[i,j])
            mask|=1<<j
            questions.append(SLOTS[j])
        assert all(bool(goal[h])==bool(goal[i]) for h in live)
        assert mask&goal[i]==goal[i]
        record.append(dict(hit=bool(goal[i]),path=questions))
    return dict(total=best(root,0)[0],count=len(rows),worst=best(root,0)[1],cases=record)


def run():
    raw=read('choices')
    train,unseen=split()
    trials=raw['trials']
    # Reuse only the recorded responses, with no additional hidden values.
    ledger=next(iter(trials.values()))['arms']['block']['readings']
    rows=[]
    for obs in ledger:
        row=[-1]*12
        for i,j,z,v in obs:
            row[j]=v
        rows.append(row)
    bound=oracle(rows)
    print('one-record oracle',bound['total'],bound['count'],bound['worst'],
          [(r['hit'],len(r['path'])) for r in bound['cases']])
    out={}
    for mode in ('matched','shuffled'):
        runs=[early(train,t['arms'][mode]['readings']) for t in trials.values()]
        for r in runs:
            r['error']=error(tuple(r['clauses']))
        print(mode,sum(r['stop'] for r in runs),sum(r['stop'] and r['error']==[0,0] for r in runs),
              np.mean([r['cost'] for r in runs]),max(r['cost'] for r in runs))
        out[mode]=runs
    m=sum(r['hit'] for r in bound['cases'])
    n=len(rows)-m
    exact=5+4*Fraction(n,m+1)
    save(OUT/'stop.json',dict(oracle=bound,orders=out,population_mean=str(exact),worst=5+4*n))


if __name__=='__main__':
    run()
