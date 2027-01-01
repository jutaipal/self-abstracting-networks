"""Empirical continuous feature search with the SAN urHASA term writer."""
import itertools
from pathlib import Path
import sys
import operator
import numpy as np
from san.hasa.urhasa import Language,Op
from san.hasa.urhasa.terms import extend,evaluate,expand
from san.hasa.urhasa.writer import _search,_splits
from san.hasa.urhasa.abstract import Code,Program,abstract
from .panels import train_rows,store

OPS = Language("responses",(Op("abs",1,abs),Op("pos",1,lambda x:np.maximum(x,0)),
        Op("+",2,operator.add),Op("-",2,operator.sub),Op("*",2,operator.mul),
        Op("max",2,np.maximum)))
CODE = Code(OPS)
GRID = tuple(itertools.product(range(-2,3),repeat=2))


def schema(n):
    return Language("columns",tuple(Op(str(i),2,lambda x,y:x) for i in range(n)))


def candidates(seed):
    # Collect a finite set of scalar behaviours for the exact writer to translate.
    env = extend(OPS,seed)
    ops = tuple(reversed(tuple(env.values()))) if seed else OPS.ops
    levels = [[tuple(x) for x in zip(*GRID)]]
    seen = dict.fromkeys(levels[0])
    for size in (1,2):
        layer = []
        for op in ops:
            for counts in _splits(size-1,op.arity):
                for args in itertools.product(*(levels[j] for j in counts)):
                    key = tuple(int(op.apply(*a)) for a in zip(*args))
                    if key not in seen:
                        seen[key] = None
                        layer.append(key)
        levels.append(layer)
    rules,tried,capped = _search(2,GRID,seen.keys(),ops,2,20000)
    assert not capped and len(rules)==len(seen)
    # Ignore transformations with identical linear span given input and previous terms.
    base = np.array([*zip(*GRID),[1]*len(GRID)],float).T
    for body in seed:
        base = np.column_stack((base,[OPS.evaluate(body,*x) for x in GRID]))
    projection = np.eye(len(GRID))-base@np.linalg.pinv(base)
    spans,terms = set(),[]
    for signature,rule in rules.items():
        col = projection@np.asarray(signature,float)
        if np.linalg.norm(col)<1e-8:
            continue
        col /= col[np.flatnonzero(abs(col)>1e-8)[0]]
        key = tuple(col.round(8))
        if key in spans:
            continue
        spans.add(key)
        terms.append(rule)
    return terms,tried,len(seen)


def matrix(p,terms):
    a,b = np.moveaxis(p.astype(float)/8,2,0)
    return np.concatenate([a,b]+[OPS.evaluate(t,a,b) for t in terms],axis=2)


def centre(a):
    return a-a.mean(1,keepdims=True)


def fit(x,y,reg,diag=False):
    if diag:
        n,m,k = x.shape
        x = x.reshape(n,m,-1,10).transpose(0,3,1,2).reshape(n*10,m,-1)
        y = y.transpose(0,2,1).reshape(n*10,m,1)
    t = x.transpose(0,2,1)
    gram = t@x
    ridge = reg*np.maximum(1e-8,np.trace(gram,axis1=1,axis2=2)/x.shape[2])
    w = np.linalg.solve(gram+ridge[:,None,None]*np.eye(x.shape[2]),t@y)
    return w.reshape(n,10,-1).transpose(0,2,1) if diag else w


def loss(train,valid,terms):
    p,y = train
    q,z = valid
    x = matrix(p,terms)
    r = y.astype(float)-p.astype(float).sum(2)
    w = fit(centre(x),centre(r),.03)
    hat = q.astype(float).sum(2)+r.mean(1,keepdims=True)+(matrix(q,terms)-x.mean(1,keepdims=True))@w
    return float(np.mean((z-hat)**2))


def induce(train,valid):
    terms,trace = [],[]
    for stage in range(2):
        choices,tried,n = candidates(tuple(terms))
        scores = []
        for rule in choices:
            body = expand(rule,terms)
            scores.append(dict(term=rule,expanded=body,mse=loss(train,valid,terms+[body])))
        i = min(range(len(scores)),key=lambda j:(scores[j]["mse"],j))
        trace.append(dict(tried=tried,behaviours=n,baseline=loss(train,valid,terms),
                          winner=i,candidates=scores))
        terms.append(scores[i]["expanded"])
    return terms,trace


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    record,bank = {},[]
    for key,(train,valid) in train_rows("donors"):
        terms,trace = induce(train,valid)
        bank.extend(terms)
        record[key] = trace
        print(key,terms,[(s["tried"],s["behaviours"],len(s["candidates"]),s["baseline"],
                            s["candidates"][s["winner"]]["mse"]) for s in trace],flush=True)
    source = schema(len(bank))
    p = Program((),tuple(bank))
    original = CODE.encode(p,source)
    for _ in range(4):
        new,_ = abstract(p,source,CODE)
        if p==new:
            break
        p = new
    bits = CODE.encode(p,source)
    assert CODE.decode(bits,source,OPS)==p
    assert [expand(r,p.definitions) for r in p.rules]==bank
    store(out/"search.json.gz",record)
    store(out/"dictionary.json",dict(code=bits,original=original,terms=bank))
    print("writer bits",len(original),len(bits))


def restore(out):
    import json
    d = json.loads((out/"dictionary.json").read_text())
    p = CODE.decode(d["code"],schema(6),OPS)
    t = [expand(r,p.definitions) for r in p.rules]
    return {k:t[2*i:2*i+2] for i,k in enumerate(("centre","horizontal","checkerboard"))}


if __name__=="__main__":
    run(Path(sys.argv[1]))
