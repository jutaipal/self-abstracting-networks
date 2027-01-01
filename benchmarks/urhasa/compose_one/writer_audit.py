"""Compile numerical predictions, with no access to test labels."""
from fractions import Fraction

from san.hasa.urhasa import Language,Op,learn,Writer
from san.hasa.urhasa.arithmetic import generators
from san.hasa.urhasa.abstract import Code,Program
from san.hasa.urhasa.terms import extend,evaluate
from tables import MON


def atom(record):
    # SC gives a linear sum of named features. Free polynomials use exact
    # rational coefficients. The same operation executes on integers.
    parts = [(name,ix,round(w)) for name,ix,w in record['sc_specs'] if round(w)]

    def execute(x,y):
        pieces = []
        for name,ix,w in parts:
            v = (x,y)[ix[0]]
            if name=='pair_prod':
                v = v*(x,y)[ix[1]]
            pieces.append((w,v))
        if hasattr(x,'terms'):
            return type(x).collect((mon,w*c) for w,v in pieces for mon,c in v.terms)
        return sum(w*v for w,v in pieces)
    return execute


def polynomial(coeff):
    terms = [(m,int(c)) for m,c in zip(MON,coeff,strict=True) if c]

    def evaluate_polynomial(*args):
        first = args[0]
        parts = []
        for m,c in terms:
            v = args[m[0]]
            for j in m[1:]:
                v = v*args[j]
            parts.append((c,v))
        if hasattr(first,'terms'):
            return type(first).collect((k,Fraction(c)*v) for c,t in parts for k,v in t.terms)
        return sum(c*t for c,t in parts)
    return evaluate_polynomial


def compile_all(bank,space):
    lang = Language('SC',tuple(Op('u'+str(i),2,atom(rec))
                              for i,rec in enumerate(bank['learned']) if rec['accepted']))
    goals = Language('predictions',tuple(Op('p'+str(i),3,polynomial(c))
                                        for i,c in enumerate(space.coeff)))
    w = learn(goals,lang,symbols=generators,max_ops=2,budget=3000,rounds=0)
    assert not w.missing
    rebuilt = Writer.decode(w.encode(),goals,lang,symbols=generators)
    return lang,rebuilt.program.rules,w.history[-1].attempts


def executable(lang,body):
    code = Code(lang)
    interface = Language('new',(Op('new',3,lambda *_:None),))
    bits = code.encode(Program((body,),(('@0',0,1,2),)),interface)
    obj = code.decode(bits,interface,lang)
    assert obj.definitions==(body,) and obj.rules==(('@0',0,1,2),)
    env = extend(lang,obj.definitions)
    node = obj.rules[0]

    def replay(inputs):
        return tuple(evaluate(expr,inputs.T,env) for expr in
                     (node,('u0',node,3),('@0',node,3,4)))
    return bits,replay
