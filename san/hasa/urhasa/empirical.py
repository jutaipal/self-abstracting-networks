"""Opt-in numerical urHASA search. Exact writers remain unchanged.

Generate joint, not necessarily separable terms. Rank executable, quantized
programs by conditional prefix length. Data equality is never used as formal
term equality. Caller supplies the observations, predictive tasks and split.
"""
from functools import lru_cache
from itertools import combinations, product
import numpy as np
from .terms import Language,Op,extend,evaluate
from .abstract import Code,Program,abstract
from .writer import UrHASA


def ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a+b),where=np.abs(b)>1e-10)


LANG = Language("array",(
    Op("add",2,np.add),Op("sub",2,np.subtract),Op("mul",2,np.multiply),
    Op("div",2,ratio),Op("cross",2,np.cross),
    Op("dot",2,lambda a,b: np.sum(a*b,axis=-1,keepdims=True)),
    Op("unit",0,lambda:np.array(1.))))
SOURCE = Language("two terms",(Op("signal",4,lambda *x:None),Op("gain",2,lambda *x:None)))
CODE = Code(LANG)


def quant(x,p):
    # p-bit signed code, fixed-point values in [-1,1] (one unused word).
    scale = 2**(p-1)-1
    return np.rint(np.clip(x,-1.,1.)*scale)/scale


def signed(x,p,span=1.):
    if abs(x)>span:
        raise ValueError("coefficient outside codebook")
    return format(round(x/span*(2**(p-1)-1))+2**(p-1),f"0{p}b")


def unpack(bits,p,span=1.):
    if len(bits)%p:
        raise ValueError("partial coefficient")
    return np.array([(int(bits[i:i+p],2)-2**(p-1))*span/(2**(p-1)-1)
                     for i in range(0,len(bits),p)])


def lengths(pred,actual,step):
    """One Rice parameter per block, over signed integer residuals.

    Selecting k to minimize length is exact by discrete convexity. The
    difference between adjacent costs increases monotonically with k.
    """
    pred = np.asarray(pred)
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite prediction")
    pred = np.clip(pred,-64,64)
    r = (np.rint(actual/step)-np.rint(pred/step)).astype(np.int64).reshape(len(pred),-1)
    z = (r<<1) ^ (r>>63)
    n = z.shape[1]
    k = np.maximum(0,np.floor(np.log2(1+z.mean(axis=1))).astype(int))
    def price(s):
        return 5+n*(1+s)+np.right_shift(z,s[:,None]).sum(axis=1)
    cost = price(k)
    for direction in (-1,1):
        while True:
            other = np.clip(k+direction,0,31)
            trial = price(other)
            use = trial<cost
            if not use.any():
                break
            cost[use],k[use] = trial[use],other[use]
    return cost,k


def pair_features(x,kind):
    """All SO(3)-equivariant nonconstant terms of degree <=2 on vector ports."""
    n = x.shape[1]
    if kind=="vector":
        i,j = np.triu_indices(n,1)
        return np.concatenate((x,np.cross(x[:,i],x[:,j])),axis=1).transpose(0,2,1)
    if kind=="scalar":
        i,j = np.triu_indices(n)
        return np.sum(x[:,i]*x[:,j],axis=-1)
    raise ValueError(kind)


@lru_cache(None)
def supports(n,k):
    return np.array(list(combinations(range(n),k)))


@lru_cache(None)
def vector_terms(n):
    """Every variable, binary vector edit, and contraction with <=1 such edit."""
    ports = tuple(range(n))
    edits = [(op,a,b) for op in ("add","sub","cross") for a,b in combinations(ports,2)]
    terms = list(ports)+edits
    for slot in (None,0,1,2):
        for a,b,c in product(*(edits if i==slot else ports for i in range(3))):
            if slot==2 or (type(b) is int and type(c) is int and b>c):
                continue  # symmetric dot
            terms.append(("mul",a,("dot",b,c)))
    return tuple(terms)


@lru_cache(None)
def scalar_terms():
    layers = [[0,1,("unit",)]]
    for size in (1,2):
        layer = []
        for i in range(size):
            for a,b in product(layers[i],layers[size-i-1]):
                for op in ("add","sub","mul","div"):
                    if op in ("add","mul") and repr(a)>repr(b):
                        continue
                    layer.append((op,a,b))
        layers.append(layer)
    return tuple(t for layer in layers for t in layer)


@lru_cache(None)
def encode_pair(signal,gain):
    program = Program((),(signal,gain))
    for _ in range(4):
        smaller,_ = abstract(program,SOURCE,CODE)
        if smaller==program:
            break
        program = smaller
    payload = CODE.encode(program,SOURCE)
    if CODE.decode(payload,SOURCE,LANG)!=program:
        raise ArithmeticError("program failed round trip")
    return payload


def apply_pair(payload,inputs,weights):
    program = CODE.decode(payload,SOURCE,LANG)
    env = extend(LANG,program.definitions)
    signal,gain = program.rules
    return (evaluate(signal,inputs,env),None if gain is None else evaluate(gain,weights,env))


class EmpiricalUrHASA(UrHASA):
    """Numerical program generator for paired states and directed responses."""
    @staticmethod
    def relations(before,after,kind,precision):
        # One total-least-squares proposal for every possible support, including
        # mixed terms. Scaling uses input amplitude rather than near-zero changes.
        x = pair_features(before,kind)
        y = pair_features(after,kind)
        n = x.shape[-1]
        scale = np.linalg.norm(x.reshape(-1,n),axis=0)
        if not np.all(scale>0):
            raise ValueError("unobserved feature")
        delta = (y-x).reshape(-1,n)/scale
        gram = delta.T@delta
        for k in range(1,n+1):
            idx = supports(n,k)
            sub = gram[idx[:,:,None],idx[:,None,:]]
            _,vectors = np.linalg.eigh(sub)
            coef = vectors[:,:,0]/scale[idx]
            peak = np.argmax(abs(coef),axis=1)
            coef /= coef[np.arange(len(coef)),peak,None]
            w = np.zeros((len(idx),n))
            w[np.arange(len(idx))[:,None],idx] = quant(coef,precision)
            yield w

    @staticmethod
    def signals(inputs):
        for t in vector_terms(len(inputs)):
            yield t,LANG.evaluate(t,*inputs)

    @staticmethod
    def gains(a,b):
        for t in scalar_terms():
            yield t,np.broadcast_to(LANG.evaluate(t,a,b),a.shape)
