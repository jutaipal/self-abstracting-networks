"""Numeric SC source discovery followed by exact urH-ASA translation."""
import hashlib
from operator import add, sub, mul

import numpy as np

from san.visionary.semantic_composer import SemanticComposer
from san.hasa.urhasa import Language, Op, learn, Writer
from san.hasa.urhasa.arithmetic import generators
from san.hasa.urhasa.terms import substitute
from san.hasa.urhasa.abstract import Code, Program

NATIVE = Language('integer', (Op('plus',2,add), Op('minus',2,sub), Op('times',2,mul),
                              Op('neg',1,lambda x:(x-x)-x), Op('double',1,lambda u:u+u)))


def scaled(n,u):
    # Works for free polynomial generators and scalar samples alike.
    z = u-u
    for _ in range(abs(n)):
        z = z+u
    return z if n>=0 else (z-z)-z


def contribution(kind,n):
    if kind=='lin':
        return lambda x:scaled(n,x)
    if kind=='pair_prod':
        return lambda x,y:scaled(n,x*y)
    raise ValueError(kind)


def discover(episodes, seed, *, max_ops=4):
    evidence, signature, aliases = [], [Op('merge',2,add)], {}
    sc = SemanticComposer()
    for i,(x,y) in enumerate(episodes):
        fit = sc.compose_numeric(x,y,seed=seed*10+i)
        st = fit.stabilizer_
        pieces, specs = [], []
        for (kind,args),coef in zip(st.term_specs_,st.term_weights_,strict=True):
            n = int(round(coef))
            specs.append([kind,list(map(int,args)),float(coef)])
            if not n:
                continue
            if kind not in ('lin','pair_prod'):
                raise ValueError(f'Unsupported SC feature {kind} in bank {seed}')
            key = (kind,n)
            if key not in aliases:
                name = 'f'+str(len(aliases))
                signature.append(Op(name,len(args),contribution(kind,n)))
                aliases[key] = name
            pieces.append((aliases[key],*map(int,args)))
        body = 0 if not pieces else pieces[0]
        for t in pieces[1:]:
            body = ('merge',body,t)
        evidence.append(dict(sc_specs=specs, source=body, sha256=hashlib.sha256(
            x.tobytes()+y.tobytes()).hexdigest(), observed=(x,y)))
    src = Language('SC terms',tuple(signature))
    w = learn(src,NATIVE,symbols=generators,max_ops=max_ops,budget=50000,rounds=2)
    if w.missing:
        raise ArithmeticError((seed,w.missing))
    w = Writer.decode(w.encode(),src,NATIVE,symbols=generators)
    for rec in evidence:
        x,y = rec.pop('observed')
        native = w.write(rec['source'])
        err = np.max(abs(NATIVE.evaluate(native,*x.T)-y))
        rec.update(term=native,max_residual=float(err),accepted=bool(err<1.e-8))
    return dict(evidence=evidence,writer=w.encode(),aliases=[
        [alias,k,n] for (k,n),alias in aliases.items()])


def as_term(t):
    return t if type(t) is int else (t[0],*(as_term(c) for c in t[1:]))


def terms(memory):
    return [as_term(r['term']) if r['accepted'] else None for r in memory['evidence']]


def call(body,args):
    return substitute(body,args)


def save_macro(term):
    # No hidden target table is used. Definition zero can be called by a future task.
    code = Code(NATIVE)
    interface = Language('new', (Op('new',3,lambda *_:None),))
    bitstring = code.encode(Program((term,),(('@0',0,1,2),)),interface)
    prog = code.decode(bitstring,interface,NATIVE)
    assert prog.definitions == (term,) and prog.rules == (('@0',0,1,2),)
    return bitstring,prog
