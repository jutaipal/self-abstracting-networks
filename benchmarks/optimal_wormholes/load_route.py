"""A paid interface to fit queries. This module never sees test outcomes."""
from dataclasses import dataclass
from functools import reduce
import operator
import numpy as np
from paired_search import PRICE
from load_forms import WORK,discover,Layer1
from load_train import FAIL,limit

@dataclass
class Choice:
    path:tuple
    paid:int
    e:int
    quote:object
    rank:int
    opened:dict

    def row(self):
        q=self.quote
        return dict(path='/'.join(map(str,self.path)),loaded=reduce(operator.or_,self.path),
            paid=self.paid,e=self.e,source=-1 if q is None else q.source,
            keep=-1 if q is None else q.keep,bits=0 if q is None else q.bits,
            sse=0 if q is None else q.sse,run=0 if q is None else q.run,
            exact='' if q is None else int(q.exact),program=0 if q is None else q.program)

def choose(opened,b,e,exact=False):
    paid=sum(WORK[m] for m in opened)
    assert len(opened)<=3 and paid<=b
    valid=(q for g in opened.values() for q in g if (q.exact or not exact)
           and q.sse<=e and q.run+paid<=b and q.keep&q.source==q.keep)
    q=min(valid,key=lambda v:v.bits*4096+v.run,default=None)
    rank=paid+(FAIL if q is None else q.bits*4096+q.run)
    return Choice(tuple(opened),paid,e,q,rank,opened.copy())

def order(method,b,j,reserve):
    if method=='raw':return (0,0,0)
    if method=='portfolio':return (1,2,2)
    budget=b-WORK[0]-reserve
    route=[]
    if method=='random':
        for m in np.random.default_rng(j.seed).permutation(np.arange(1,64)):
            if WORK[m]<=budget:
                budget-=WORK[m]
                route.append(int(m))
                if len(route)==2:break
    elif method=='withdraw':
        m=63
        while m:
            if WORK[m]<=budget:
                budget-=WORK[m]
                route.append(m)
                if len(route)==2:break
            m=min((m^(1<<a) for a in range(6) if m>>a&1),key=lambda k:(PRICE[k],k))
    else:raise ValueError(method)
    a,c=(route+[0,0])[:2]
    return a,c,c

def route(j,b,k,method,rule=None,reader=None):
    assert j.part.max()==1 and b>=WORK[0]
    opened={}
    def buy(m):
        if m in opened or sum(WORK[a] for a in opened)+WORK[m]>b:return False
        if reader is None:
            bank=Layer1(j.x,j.part==0)
            opened[m]=discover(bank,j,m)
        else:opened[m]=reader(m)
        return True
    assert buy(0)
    e=limit(j,opened[0],k)
    start=choose(opened,b,e)
    if rule is None:rule=order(method,b,j,opened[0][0].run)
    a,miss,gain=rule
    if a and buy(a):
        hit=choose(opened,b,e).rank<start.rank
        nxt=gain if hit else miss
        if nxt:buy(nxt)
    return choose(opened,b,e)
