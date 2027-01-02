"""Blind contrasts from exact finite hypotheses. No test generation imports."""
from itertools import product
from fractions import Fraction
import json
from pathlib import Path
import numpy as np

from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine

SETTINGS = {
    "S": ("closed","left","right","both"),
    "T": ("sham","launch"),
    "R": ("ordinary","restore"),
    "E": ("00","01","10","11"),
}


def profiles(kind):
    """Rows are candidate count tables per 32 trials. Hulls allow mixtures."""
    def rows(label):
        if kind == "S":
            return [(d,d+a,d+b,d+a+b+8*label)
                    for d,a,b in product((0,8),repeat=3)]
        if kind == "T":
            return [(b,b+8*label) for b in (0,8)]
        if kind == "R":
            return [(16+b,16*label+b) for b in (0,16)]
        if kind == "E":
            if label:
                return [(28,28,28,4)]
            return [tuple(32*int(x==y) for x in (a,b) for y in (c,d))
                    for a,b,c,d in product((0,1),repeat=4)]
        raise KeyError(kind)
    return tuple(np.array(rows(j),dtype=int) for j in (0,1))


def design(kind):
    settings=SETTINGS[kind]
    models=profiles(kind)
    n=len(settings)
    actions={}
    for i in range(n):
        for sign in (1,-1):
            def include(v,i=i,sign=sign):
                # One reading per setting. Canonical order and overall sign.
                if any(v[i:]) or (not any(v) and sign==-1):
                    return None
                return v[:i]+(sign,)+v[i+1:]
            actions[(settings[i],sign)]=include

    def sensor(v):
        if not any(v):
            return None
        values=[matrix@v for matrix in models]
        return [a.min() for a in values],[a.max() for a in values]

    def winner(action_set):
        for cost in range(1,n+1):
            probes=Engine.probes((0,)*n,action_set,{"counts":sensor},depth=cost)
            plan=Engine.design([0,1],probes,radius=0,max_readings=1)
            if plan.indices:
                return probes[plan.indices[0]],int(plan.gap)
        return None

    p,gap=winner(actions)
    order=dict(p.word)
    weights=[order.get(k,0) for k in settings]
    size=len(p.word)
    result=dict(settings=settings,coefficients=weights,cost=size,
                low=p.low.astype(int).tolist(),high=p.high.astype(int).tolist(),
                gap=gap,strict_error_limit=str(Fraction(gap,2*size)),
                all_plus=winner({k:f for k,f in actions.items() if k[1]>0}) is not None)
    # Exhaustive ternary scan with ordinary integer arithmetic.
    hist=[]
    for v in product((-1,0,1),repeat=n):
        if not any(v):
            continue
        y=[[sum(int(a)*b for a,b in zip(row,v)) for row in mat] for mat in models]
        separation=max(min(y[1])-max(y[0]),min(y[0])-max(y[1]))
        if separation>0:
            hist.append((sum(abs(a) for a in v),-separation))
    assert min(hist)==(size,-gap)
    assert result["cost"]==n
    # Touching closed intervals must not pass. Use doubled counts.
    twice=type(p)(p.word,p.sensor,2*p.low,2*p.high)
    assert Engine.design([0,1],[twice],radius=gap-1,max_readings=1).indices
    assert not Engine.design([0,1],[twice],radius=gap,max_readings=1).indices
    # A second name for the same response profile must be indistinguishable.
    def twin(v):
        if not any(v):
            return None
        lo,hi=sensor(v)
        return [lo[1],lo[1]],[hi[1],hi[1]]
    same=Engine.probes((0,)*n,actions,{"counts":twin},depth=n)
    assert not Engine.design([0,1],same,radius=0,max_readings=2).indices
    return result


def omission(kind):
    """Same full raw observations on both sides when any one setting is absent.
    For E build a local mixture. This is stronger than checking signed contrasts.
    """
    left,right=profiles(kind)
    n=left.shape[1]
    witnesses=[]
    if kind=="E":
        # Mix two deterministic agreement patterns in 7:1 ratio. A shared
        # simultaneous random output flip makes both marginals balanced.
        left=np.array([(7*x+y)//8 for x in left for y in left])
    for j in range(n):
        cols=[i for i in range(n) if i!=j]
        a,b=next((a,b) for a in left for b in right if np.array_equal(a[cols],b[cols]))
        assert a[j]!=b[j]
        witnesses.append([j,a.tolist(),b.tolist()])
    return witnesses


if __name__=="__main__":
    assert __debug__
    out=Path("out")
    out.mkdir(exist_ok=True)
    plans={k:design(k) for k in SETTINGS}
    print(plans)
    (out/"plans.json").write_text(json.dumps(plans,indent=1)+"\n")
    (out/"omission.json").write_text(json.dumps({k:omission(k) for k in SETTINGS},indent=1)+"\n")
