"""Induce a family of panels. Input is only responses and a trained numerical reader."""
from itertools import permutations,combinations
import numpy as np
from .learn import decode
from .policy import canonical
from .plan import solve,verify


def read(raw,tests,reader):
    return [tuple(tuple(decode(t,z,reader) for z in row)
                  for t,row in zip([tests[k] for k in sorted(tests)],panel,strict=True))
            for panel in raw]


def proj(panel,order):
    return tuple(tuple(panel[j][c] for c in (0,*(k+1 for k in order))) for j in order)


def pack(panel):
    return sum(int(x)<<i for i,x in enumerate(v for r in panel for v in r))


def complete(observed,n):
    # Enumerate *unstructured* panels, without partitions or switch information.
    # Retain those whose every induced subpanel appears (up to operation order).
    rows=np.arange(1<<(n*(n+1)),dtype=np.uint32)
    counts=[len(rows)]
    size=len(observed[0])
    for k in range(1,size+1):
        allowed={pack(proj(p,ix)) for p in observed for ix in permutations(range(size),k)}
        lut=np.zeros(1<<(k*(k+1)),bool)
        lut[list(allowed)]=True
        for ix in combinations(range(n),k):
            cols=[0]+[i+1 for i in ix]
            offsets=[j*(n+1)+c for j in ix for c in cols]
            index=sum(((rows>>a)&1)<<j for j,a in enumerate(offsets))
            rows=rows[lut[index]]
        counts.append(len(rows))
    result=[tuple(tuple((int(w)>>(j*(n+1)+i))&1 for i in range(n+1)) for j in range(n)) for w in rows]
    return result,counts


def empirical(panels,binary):
    n=len(panels[0])
    actions,columns=[],set()
    for j in range(n):
        for c in range(n+1):
            col=tuple(p[j][c] for p in panels)
            if col not in columns and len(set(col))>1:
                actions.append((j,c-1 if c else None))
                columns.update([col,tuple(1-v for v in col)])
    labels={}
    worlds=[]
    for serial,p in enumerate(panels):
        key=canonical(p)
        row=[p[j][0 if i is None else i+1] for j,i in actions]
        worlds.append(dict(group=key,label=labels.setdefault(key,len(labels)),bits=[r[0] for r in p],
                           id=serial,row=row))
    proof=verify(binary,actions,worlds)
    result=dict(actions=actions,worlds=worlds,proof=proof)
    for i,k in enumerate(('label','id')):
        result[k]=solve(worlds,k,proof[0][i])
    return result
