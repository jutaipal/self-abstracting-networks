"""A repeated measurement must come from the same context as the second batch."""
from itertools import combinations
from collections import Counter
import numpy as np
from fit import save
from incomplete.prepare import Replay
from exceptions.rules import fit,EDGES
from exceptions.screen import error
from .design import read,OUT
from .acquire import BASE,split
from .stop import test


def positions(obs):
    equal=next((i,j) for i,j in EDGES if obs[i][-1]==obs[j][-1])
    i,j=equal
    return [i,j,3-i-j]


def enumerate_checks(x,held,donors):
    rows=[]
    for h in held:
        a=x[h,list(BASE)]
        i,j=next((i,j) for i,j in EDGES if a[i]==a[j])
        for d in donors:
            if x[d,4*i+j+1]==a[i] or x[d,4*j+i+1]==a[j]:
                continue
            same=(a==x[d,list(BASE)])[[i,j,3-i-j]]
            rows.append(dict(start=int(h),donor=int(d),signature=same.astype(int).tolist(),
                             aligned=bool(same.all())))
    counts=[]
    for k in range(4):
        for sel in combinations(range(3),k):
            fp=sum(not r['aligned'] and all(r['signature'][i] for i in sel) for r in rows)
            counts.append(dict(subset=sel,false_accept=fp))
    return dict(candidates=rows,checks=counts)


def run_trial(train,records,repeat,rollback,get):
    x=train.tolist()
    audit=[]
    cost=0
    stop=False
    for obs in records:
        row=[-1]*12
        for _,j,z,b in obs[:4]:
            row[j]=b
        cost+=4
        first=obs[3][1]
        if row[first]!=row[(first//4)*4]:
            row[obs[4][1]]=obs[4][-1]
            cost+=1
            if test(obs):
                stop=True
                # The channel is attached to the batch. It returns an integer
                # and decoded permission without revealing the source schedule.
                for k in repeat:
                    j=BASE[positions(obs)[k]]
                    v,z=get(obs,j)
                    cost+=1
                    audit.append([cost,j,z,v])
                    if v!=row[j]:
                        stop=False
                        break
        if stop or not rollback:
            x.append(row)
        if stop:
            break
    return dict(stop=stop,cost=cost,checks=audit,clauses=fit(np.array(x)).tolist())


def run():
    trials=read('choices')['trials']
    train,held=split()
    sensor=Replay()
    def get(obs,j):
        origin=obs[3][0]
        v=sensor.read(origin,j)
        return v,int(sensor.logs[-1][2])
    cases={}
    clauses={}
    for mode in ('matched','shuffled'):
        for name,subset in [('none',()),('one',(0,)),('two',(0,2))]:
            for rollback in (False,True):
                key=f'{mode}_{name}_{int(rollback)}'
                results=[run_trial(train,t['arms'][mode]['readings'],subset,rollback,get)
                         for t in trials.values()]
                for r in results:
                    ids=tuple(r.pop('clauses'))
                    r['errors']=error(ids)
                    r['model']=clauses.setdefault(ids,len(clauses))
                cases[key]=dict(stop=sum(r['stop'] for r in results),
                      correct=sum(r['stop'] and r['errors']==[0,0] for r in results),
                      mean=float(np.mean([r['cost'] for r in results])),
                      worst=max(r['cost'] for r in results),traces=results)
                print(key,*(cases[key][k] for k in ('stop','correct','mean','worst')))
    # Open all histories only for exhaustive checking after the trials.
    full=np.array([[sensor.read(i,j) for j in range(12)] for i in range(22)])
    audits={}
    for name,donors in [('mixed',held),('all',range(len(full)))]:
        audits[name]=enumerate_checks(full,held,donors)
        print(name,len(audits[name]['candidates']),audits[name]['checks'])
    save(OUT/'guard.json',dict(cases=cases,audits=audits,models=list(clauses)))


if __name__=='__main__':
    run()
