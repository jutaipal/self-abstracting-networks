"""New numerical histories and anonymous control schedules. No calls into inference."""
from itertools import product
import numpy as np
import data
from .simulator import scalar


def example(n):
    s=85800+n
    rng=np.random.default_rng(s)
    abc=np.array([[17,-4,1],[2,18,-1],[19,6,1]] if n==3 else
                 [[20,-3,1],[7,21,1],[-2,22,-1],[-23,8,1]])
    a,b=rng.permutation(n),rng.permutation(n)
    rules=[]
    for left,right in zip(a,b):
        raw=list(map(int,rng.choice(3,2,replace=False)))
        rules.append([raw+['u'+str(left)],raw+['u'+str(right)]])
    ts=data.legal(rules,1)+data.legal(rules,2)
    rng.shuffle(ts)
    x,_,_=data.history_design(s,0,len(data.legal(rules,1)),len(ts))
    return (data.fit_inputs(s,abc),x,data.oracle(abc,ts,x),data.pools(s,0)[0],s),abc,rules


def settings(n):
    for group in product(range(n),repeat=n):
        if any(c>1+max(group[:i],default=-1) for i,c in enumerate(group)):
            continue
        for bits in product((0,1),repeat=max(group)+1):
            yield group,bits


def measurements(abc,tests):
    rng=np.random.default_rng(85800)
    n=len(abc)
    panels=[]
    for group,bits in settings(n):
        panels.append([[scalar(abc,tests[name],group,bits,q,int(rng.integers(3)))
                       for q in [None,*range(n)]] for name in sorted(tests)])
    rng.shuffle(panels)
    return panels
