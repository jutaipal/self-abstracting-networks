"""Sealed synthetic catalogue. The experimental policy never imports this file."""
from itertools import combinations
import numpy as np
import data
from replicate import replication
from branch.freeze import banks as earlier
from branch.stress import stress_banks


def banks():
    old=(data.banks(),replication(),earlier('primary'),earlier('replica'),stress_banks())
    excluded={tuple(sorted((a*c,b*c))) for seq in old for _,abc in seq for a,b,c in abc}
    for start,lo,hi in [(85600,1,8),(85700,9,12)]:
        rng=np.random.default_rng(start)
        pool=[(a,b) for a,b in combinations(range(-hi,hi+1),2)
              if a*b and a!=-b and max(abs(a),abs(b))>=lo and (a,b) not in excluded]
        rng.shuffle(pool)
        for s in range(start+1,start+9):
            pairs=[pool.pop() for _ in range(4)]
            abc=[]
            for a,b in pairs:
                if rng.integers(2):
                    a,b=b,a
                c=int(rng.choice([-1,1]))
                abc.append((c*a,c*b,c))
            yield s,np.array(abc)


def rules(s):
    rng=np.random.default_rng([s,222])
    left,right=rng.permutation(4),rng.permutation(4)
    result=[]
    for a,b in zip(left,right):
        leaf=list(map(int,rng.choice(3,2,replace=False)))
        result.append([leaf+['u'+str(a)],leaf+['u'+str(b)]])
    return result


def history(s,abc):
    rng=np.random.default_rng([s,223])
    law=rules(s)
    short=data.legal(law,1)+data.legal(law,2)
    rng.shuffle(short)
    x=data.past(s,0,abc)[0]
    return data.fit_inputs(s,abc),x,data.oracle(abc,short,x),data.pools(s,0)


def scalar(abc,request,group,state,switch=None,fallback=0,broken=False):
    # Physical implementation indexed by blocks, state is one bit per block.
    from evaluate import tup
    t=tup(request['term'])
    parent=int(t[0][1:])
    register=group[parent]
    settings=list(state)
    if switch is not None:
        idx=parent if broken else switch
        if not broken or idx==switch:
            settings[group[idx]]=1-settings[group[idx]]
    x=np.array([request['input']])
    if settings[register]:
        return int(data.evaluate(abc,t,x)[0])
    return int(data.evaluate(abc,t[fallback],x)[0]) if fallback else 0


def legal_functions(s,abc,grid):
    # Distinct signatures at the 35 unisolvent points. Multiple permissions for
    # the same function are combined as a union when evaluating a new state.
    table={}
    for t in data.legal(rules(s),3):
        key=tuple(data.evaluate(abc,t,grid))
        required=int(t[0][1:]) if all(type(a) is tuple for a in t[1:]) else None
        table.setdefault(key,[]).append((required,t))
    return table
