"""Secondary inversion after scoring. Use measured heights as extra data now."""
from fractions import Fraction
from pathlib import Path
import operator
import sys
import numpy as np
from scipy.special import ai_zeros

from san.hasa.urhasa import UrHASA, Writer, Language, Op
from compose import bind,join
from fit import load, write, D, G_SITE


def signature(name, constants):
    # Two unit dimensions (L,T) plus independent free port exponents.
    def vec(op):
        return lambda a,b:tuple(op(x,y) for x,y in zip(a,b,strict=True))
    ops = [Op(k,0,lambda v=v: v+(0,0)) for k,v in constants.items()]
    ops += [Op('times',2,vec(operator.add)),Op('over',2,vec(operator.sub)),
            Op('square',1,lambda t:tuple(x*2 for x in t)),
            Op('cbrt',1,lambda t:tuple(Fraction(x,3) for x in t))]
    return Language(name,ops)


def symbols(n):
    return ((0,0,1,0),(0,0,0,1))[:n]


def execute(expr, constants):
    k,*args = expr
    if not args:
        return constants[k]
    op = dict(times=operator.mul,over=operator.truediv,
              square=lambda x:x**2,cbrt=np.cbrt)[k]
    return op(*(execute(a,constants) for a in args))


def infer(data,out):
    plan = bind('height','angular_frequency')
    registry = {'height':{'ell':(1,0)},'angular_frequency':{'omega':(0,-1)}}
    a,b = join(plan)
    obs = signature('measurements',{**registry[a],**registry[b]})
    params = signature('dynamics',{'D':(2,-1),'g':(1,-2)})
    # Both bases have full rank. Equal dimensions therefore fix all monomial
    # exponents in each basis, leaving any dimensionless coefficients open.
    dual = UrHASA.fit(params,obs,symbols=symbols,max_ops=8,budget=60000,
                      rounds=2).require_total()
    record = {}
    def extract(writer,keys,label):
        packet = writer.encode()
        w = Writer.decode(packet,writer.source,writer.target,symbols=symbols)
        terms = {k:w.write((k,)) for k in keys}
        record[label]=dict(terms=terms,bits=packet,
            attempts=writer.history[-1].attempts,stages=len(writer.history))
        return lambda **values:{k:execute(expr,values) for k,expr in terms.items()}
    inverse = extract(dual.forward,('D','g'),'inverse')
    forward = extract(dual.backward,('ell','omega'),'forward')
    for d0,g0 in [(D,G_SITE),(.31,5.),(31.,.005)]:
        roundtrip=inverse(**forward(D=d0,g=g0))
        np.testing.assert_allclose([roundtrip['D'],roundtrip['g']], [d0,g0],rtol=1.e-12)
    levels = -ai_zeros(8)[0]/2**(1/3)
    a = load(data/'neutrons_train.csv')
    x = (levels[a['j'].astype(int)-1]-levels[a['i'].astype(int)-1])/(2*np.pi)
    omega = x@a['Hz']/(x@x)
    h = np.genfromtxt(data/'heights_targets.csv',delimiter=',',names=True)
    err = np.hypot(h['syst'],h['stat'])*1.e-6
    t = levels[:2]
    length = ((t/err)@(h['um']*1e-6/err))/((t/err)@(t/err))
    record['heights_individual'] = [inverse(ell=v,omega=omega)
                                     for v in (h['um']*1.e-6/t)]
    record['both']=dict(ell=length,omega=omega,**inverse(ell=length,omega=omega))
    record['reference']=dict(D=D,g=G_SITE,**forward(D=D,g=G_SITE))
    record['SC']=plan.to_dict()
    write(out/'inverse.json',record)


if __name__=='__main__':
    infer(Path(sys.argv[1]),Path(sys.argv[2]))
