"""Unlabelled response matching, reversible hidden-unit order and its bit cost."""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial, prod

import numpy as np

from .neural_archive import DenseReLU
from .primitive_transfer import read_tree
from .float_primitives import read_pairs


def _widths(net):
    return tuple(len(b) for b in net.biases[:-1])


def _check(net):
    if net.ternary or not 1<=len(_widths(net)) or max(_widths(net))>255:
        raise ValueError("expected an ordinary float32 MLP with hidden widths at most 255")


def _rank(order):
    # First digit has radix n, then n-1, ..., 1.
    unused = list(range(len(order)))
    value = 0
    for unit in order:
        j = unused.index(unit)
        value = value*len(unused)+j
        unused.pop(j)
    return value


def _unrank(width,value):
    digits = []
    for base in range(1,width+1):
        value,j = divmod(value,base)
        digits.append(j)
    if value:
        raise ValueError("rank out of range")
    items = list(range(width))
    return tuple(items.pop(j) for j in reversed(digits))


@dataclass(frozen=True)
class HiddenOrder:
    """orders[l][i] is the old unit placed at new position i."""
    orders: tuple

    def __post_init__(self):
        if not self.orders:
            raise ValueError("no hidden layers")
        maps = []
        for p in self.orders:
            a = np.asarray(p)
            if (a.ndim!=1 or a.dtype.kind not in "iu" or not 1<=len(a)<=255
                    or not np.array_equal(np.sort(a),np.arange(len(a)))):
                raise ValueError("expected a permutation of each hidden layer")
            maps.append(tuple(map(int,a)))
        object.__setattr__(self,"orders",tuple(maps))

    @property
    def widths(self):
        return tuple(map(len,self.orders))

    @property
    def bits(self):
        return (prod(factorial(w) for w in self.widths)-1).bit_length()

    def code(self):
        value = 0
        for p in self.orders:
            value = value*factorial(len(p))+_rank(p)
        return value.to_bytes((self.bits+7)//8,"little")

    @classmethod
    def decode(cls,blob,widths):
        if not widths or any(not 1<=w<=255 for w in widths):
            raise ValueError("invalid widths")
        value = int.from_bytes(blob,"little")
        maps = []
        for w in reversed(widths):
            value,local = divmod(value,factorial(w))
            maps.append(_unrank(w,local))
        out = cls(tuple(reversed(maps)))
        if value or out.code()!=blob:
            raise ValueError("invalid rank or byte count")
        return out

    def inverse(self):
        return HiddenOrder(tuple(np.argsort(p) for p in self.orders))

    def apply(self,net):
        _check(net)
        if self.widths!=_widths(net):
            raise ValueError("incompatible hidden widths")
        index = [np.arange(len(net.weights[0]))]+[np.array(p) for p in self.orders]
        index.append(np.arange(len(net.biases[-1])))
        W = tuple(w[np.ix_(i,j)].copy() for w,i,j in zip(net.weights,index,index[1:]))
        B = tuple(b[j].copy() for b,j in zip(net.biases,index[1:]))
        return DenseReLU(W,B,net.divisor)


def response_signatures(net,X):
    """Unit-norm centred activation and preactivation traces. No label input."""
    _check(net)
    x = np.asarray(X,dtype=np.float32)/np.float32(net.divisor)
    if x.ndim!=2 or len(x)<2 or x.shape[1]!=net.weights[0].shape[0]:
        raise ValueError("expected two or more common probes")
    def normalized(a):
        z = a.astype(float)
        z -= z.mean(axis=0)
        length = np.linalg.norm(z,axis=0)
        return np.divide(z,length,out=np.zeros_like(z),where=length!=0)
    layers = []
    for w,b in zip(net.weights[:-1],net.biases[:-1]):
        z = x @ w+b
        if not np.isfinite(z).all():
            raise ValueError("invalid response")
        x = np.maximum(z,0)
        layers.append((normalized(x),normalized(z)))
    return tuple(layers)


def match_signatures(reference,candidate):
    """Maximum-weight bijection. Fit each hidden layer independently."""
    from scipy.optimize import linear_sum_assignment

    if len(reference)!=len(candidate):
        raise ValueError("unequal depths")
    maps = []
    for (a,b),(u,v) in zip(reference,candidate):
        if not a.shape==b.shape==u.shape==v.shape:
            raise ValueError("unequal probe or hidden-layer dimensions")
        score = .9*(a.T@u)+.1*(b.T@v)
        _,j = linear_sum_assignment(score,maximize=True)
        maps.append(j)
    return HiddenOrder(tuple(maps))


def align_neurons(reference,candidate,X):
    """Return the aligned float32 MLP and the map needed to undo the order."""
    if (reference.divisor!=candidate.divisor or
            reference.biases[-1].shape!=candidate.biases[-1].shape):
        raise ValueError("incompatible endpoint conventions")
    p = match_signatures(response_signatures(reference,X),response_signatures(candidate,X))
    return p.apply(candidate),p


def encode_ordered(program,order=None):
    """Self-contained wrapper. The embedded graph defines the layer widths."""
    if order is not None:
        if order.widths!=_widths(program.expand()):
            raise ValueError("wrong permutation for program")
        block = order.code()
    else:
        block = b""
    if len(block)>255:
        raise ValueError("order exceeds pilot header")
    return bytes([len(block)])+block+program.code()


def decode_ordered(data):
    """Return executable, optional order. order.inverse().apply(g.expand()) restores axes."""
    if not data or len(data)<=1+data[0]:
        raise ValueError("truncated model")
    n = data[0]
    code = data[1+n:]
    graph = read_tree(code) if code[:4]==b"TRP1" else read_pairs(code)
    widths = tuple(len(l.bias) for l in graph.layers[:-1])
    order = HiddenOrder.decode(data[1:n+1],widths) if n else None
    return graph,order
