"""Fit from raw arrays. No generator, licensed productions or declared tree shapes."""
from collections import Counter,defaultdict
from itertools import combinations_with_replacement
from pathlib import Path
import sys
import math

import numpy as np

from san.hasa.urhasa import Language,Op,learn,Writer
from san.hasa.urhasa.arithmetic import generators
from san.hasa.urhasa.terms import evaluate

# The previous adapter learns arithmetic from SC-selected source features.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'compose_one'))
from memory import discover,terms,NATIVE

BUDGET = 3


def source(examples,seed):
    bank = discover(examples,seed,max_ops=5)
    if not all(r['accepted'] for r in bank['evidence']):
        raise ValueError('incomplete source fit')
    return bank


def operators(bank):
    return Language('learned',tuple(
        Op('u'+str(i),2,lambda a,b,t=t:NATIVE.evaluate(t,a,b))
        for i,t in enumerate(terms(bank)) if t is not None))


def powers(n):
    # Multilinear SC operations increase total degree by at most one per call.
    return [m for d in range(BUDGET+2) for m in combinations_with_replacement(range(n),d)]


def fit_forms(x,y):
    # Solve from 48 inputs, then independently check all 64 as integers.
    mon = powers(x.shape[1])
    design = np.column_stack([x[:,ix].prod(1) for ix in mon])
    c,_,rank,_ = np.linalg.lstsq(design[:48],y[:,:48].T,rcond=None)
    assert rank==len(mon)
    c = np.rint(c.T).astype(np.int64)
    ok = np.all(c@design.T==y,axis=1)
    return [[(m,int(v)) for m,v in zip(mon,row) if v] if good else None
            for row,good in zip(c,ok)]


def objective(poly):
    def apply(*args):
        pieces = []
        for mon,v in poly:
            if not mon:
                pieces.append(((),v))
                continue
            val = args[mon[0]]
            for j in mon[1:]:
                val = val*args[j]
            pieces.extend((k,c*v) for k,c in val.terms)
        return type(args[0]).collect(pieces)
    return apply


def parse(bank,x,y):
    polys = fit_forms(x,y)
    obs = [Op('d'+str(i),x.shape[1],objective(row))
           for i,row in enumerate(polys) if row is not None]
    if not obs:
        return [None]*len(y),dict(fits=0,attempts=0,code='')
    lang = operators(bank)
    src = Language('observations',tuple(obs))
    writer = learn(src,lang,symbols=generators,max_ops=BUDGET,budget=40000,rounds=0)
    decoded = Writer.decode(writer.encode(),src,lang,symbols=generators)
    expr = [decoded.rules.get('d'+str(i)) for i in range(len(y))]
    for t,truth in zip(expr,y):
        if t is not None:
            assert np.array_equal(lang.evaluate(t,*x.T),truth)
    return expr,dict(fits=len(obs),attempts=writer.history[-1].attempts,code=writer.encode())


def root(t):
    return t if type(t) is int else t[0]


def events(t,path=()):
    yield path,root(t)
    if type(t) is not int:
        for j,child in enumerate(t[1:]):
            yield from events(child,path+((t[0],j),))


def context(path,k):
    # Distinguish the initial symbol. No special casing of child locations.
    if not path:
        return 'start'
    suffix = path[-k:] if k else ()
    return '/'.join(f'{a}.{i}' for a,i in suffix) or '*'


def token(x):
    return str(x) if type(x) is str else 'x'+str(x)


def infer(expr,lang,n):
    """Universal context order by two-part code, no template library."""
    rows = [ev for t in expr if t is not None for ev in events(t)]
    if not rows:
        return dict(order=None,rules={},costs=[])
    v = n+len(lang.ops)
    labels = sum(op.arity for op in lang.ops)
    limit = max(len(h) for h,_ in rows)
    options = []
    for k in range(limit+1):
        buckets = defaultdict(Counter)
        for path,x in rows:
            buckets[context(path,k)][token(x)] += 1
        # Unary order. One V-bit presence mask per possible context.
        masks = 2 if k==0 else sum(labels**j for j in range(k+1))
        header = k+1+v*masks
        payload = sum(sum(counts.values())*math.log2(len(counts)) for counts in buckets.values())
        options.append((header+math.ceil(payload),k,dict(buckets),header,payload))
    _,k,rules,_,_ = min(options,key=lambda item:item[:2])
    return dict(order=k,rules=rules,costs=[dict(order=i,bits=b,model=h,ideal_payload=p)
                                          for b,i,_,h,p in options])


def score_tree(grammar,tree):
    """Positive iff all inferred productions are licensed. Empirical token prior."""
    if grammar['order'] is None:
        return 0.
    prob = 1.
    for path,x in events(tree):
        counts = grammar['rules'].get(context(path,grammar['order']),{})
        count = counts.get(token(x),0)
        if not count:
            return 0.
        prob *= count/sum(counts.values())
    return prob
