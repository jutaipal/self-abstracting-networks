"""urH-ASA term synthesis on score statistics with independent threshold calibration."""
import operator
import struct
from itertools import product
import numpy as np
from san.hasa.urhasa import Language,Op
from san.hasa.urhasa.writer import _search
from san.hasa.urhasa.terms import substitute
from . import gate

OPS = Language("boundary", (Op("abs",1,abs), Op("+",2,operator.add),
                Op("-",2,operator.sub), Op("*",2,operator.mul), Op("max",2,np.maximum)))
TAGS = {op.name:6+i for i,op in enumerate(OPS.ops)}
GAP = ("-",0,1)


def program(term):
    if type(term) is int:
        return bytes([term])
    return b"".join(program(x) for x in term[1:])+bytes([TAGS[term[0]]])


def proposals(cols,prev):
    inputs = tuple(cols)
    if prev is not None:
        inputs += (OPS.evaluate(prev,*cols),)
    # Representative response signatures for urH-ASA. Full training score decides.
    rows = np.stack([z.ravel() for z in inputs],1)
    rows = tuple(map(tuple,rows[np.linspace(0,len(rows)-1,24,dtype=int)]))
    n = len(inputs)
    goals = set(zip(*rows))
    for op in OPS.ops:
        for ports in product(range(n),repeat=op.arity):
            goals.add(tuple(op.apply(*(r[j] for j in ports)) for r in rows))
    rules,tried,capped = _search(n,rows,goals,OPS.ops,1,2000)
    assert not capped and len(rules)==len(goals)
    args = list(range(6))+[prev]
    return list(dict.fromkeys(substitute(t,args) for t in rules.values())),tried


def stress(z,w,multiplier):
    # Is the preview winner unstable along the observed correction direction?
    return (z+multiplier*(w-z)).argmax(-1)!=z.argmax(-1)


def learn(train,cal,kind):
    # Expand small numerical perturbations to expose scarce near-ties for search.
    amplifier = {'parts':1,'p7':16,'p15':4096}[kind]
    safety = {'parts':1,'p7':2,'p15':64}[kind]
    z,w = train
    z,w = z.astype(float),w.astype(float)
    cols = gate.columns(z)
    risk = stress(z,w,amplifier)
    assert risk.any()
    trace, best = [],None
    for _ in range(2):
        terms,tried = proposals(cols,best)
        rows = []
        for term in terms:
            vals = OPS.evaluate(term,*cols)
            # Minimise query rate at 98% stress-event recall. Pay for expression size on ties.
            cut = float(np.quantile(vals[risk],.98,method='higher'))
            rows.append((int((vals<=cut).sum()),len(program(term)),term))
        best = min(rows,key=lambda row:row[:2])[2]
        trace.append(dict(tried=tried,rows=rows,best=best))
    summary = dict(rounds=trace,stress_cases=int(risk.sum()),amplifier=amplifier,safety=safety)
    for name,t in [('learned',best),('gap',GAP)]:
        cuts = []
        for u,v in [train,cal]:
            a,b = u.astype(float),v.astype(float)
            e = stress(a,b,safety)
            value = OPS.evaluate(t,*gate.columns(a))
            if e.any():
                cuts.append(float(value[e].max()))
        # If neither data split has an event reserve the smallest 1% of scores.
        threshold = max(cuts) if cuts else float(np.quantile(OPS.evaluate(t,*cols),.01))
        code = struct.pack('<d',threshold)+program(t)
        record = dict(term=t,threshold=threshold,code=code.hex())
        for tag,(u,v) in zip(('train','cal'),(train,cal)):
            active = gate.select(code,u)
            events = stress(u.astype(float),v.astype(float),safety)
            assert not (events & ~active).any()
            assert np.array_equal(active,OPS.evaluate(t,*gate.columns(u))<=threshold)
            record[tag] = dict(query=int(active.sum()),total=active.size,
                      changes=int((u.argmax(-1)!=v.argmax(-1)).sum()),near=int(events.sum()))
        summary[name] = record
    return summary
