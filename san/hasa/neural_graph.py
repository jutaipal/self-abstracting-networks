"""Reversible shared signed sums for ternary ReLU networks.

References are signed, one-based int16 IDs. Each new unit is the sum of two
earlier signed terms. ReLU remains at the original layer boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

from .neural_archive import DenseReLU, integer_input

SHIFT = (1., .125, 8., .125, 1.)


def _inline(U, index, pair):
    """Expand one unreferenced-by-definitions column in the output expressions."""
    active = U[index] != 0
    for ref in pair:
        j = abs(ref)-1
        if np.any(U[j,active]):
            raise ValueError("overlapping supports in a signed sum")
        U[j,active] = U[index,active] * (1 if ref>0 else -1)


@dataclass
class SumLayer:
    n_inputs: int
    pairs: tuple
    readout: np.ndarray
    bias: np.ndarray

    @property
    def depth(self):
        depth = [0]*self.n_inputs
        for a,b in self.pairs:
            depth.append(1+max(depth[abs(a)-1],depth[abs(b)-1]))
        return max(depth)

    @property
    def additions(self):
        # Accumulate into the bias, counting one signed add per nonzero.
        return len(self.pairs)+int(np.count_nonzero(self.readout))

    def weights(self):
        U = self.readout.copy()
        for j in reversed(range(len(self.pairs))):
            i = self.n_inputs+j
            if not np.any(U[i]):
                raise ValueError("unused primitive")
            _inline(U,i,self.pairs[j])
        return U[:self.n_inputs].copy()

    def evaluate(self,x):
        # Integer-only kernel called after a network-wide accumulator check.
        bank = np.empty((self.readout.shape[0],len(x)),dtype=np.int64)
        bank[:self.n_inputs] = x.T
        for i,(a,b) in enumerate(self.pairs,self.n_inputs):
            if b>0:
                np.add(bank[a-1],bank[b-1],out=bank[i])
            else:
                np.subtract(bank[a-1],bank[-b-1],out=bank[i])
        out = np.broadcast_to(self.bias,(len(x),len(self.bias))).astype(np.int64)
        for j,u in enumerate(self.readout.T):
            # Split sums for a vectorised reference interpreter. The addition
            # count describes the signed circuit, not NumPy's implementation.
            out[:,j] += bank[u>0].sum(axis=0)
            out[:,j] -= bank[u<0].sum(axis=0)
        return out

    def code(self):
        parts = [struct.pack("<HHH",self.n_inputs,len(self.bias),len(self.pairs)),
                 self.bias.astype("<i4").tobytes(),np.asarray(self.pairs,dtype="<i2").tobytes()]
        for u in self.readout.T:
            nz = np.flatnonzero(u)
            parts.append(struct.pack("<H",len(nz)))
            parts.append(((nz+1)*u[nz]).astype("<i2").tobytes())
        return b"".join(parts)

    def bill(self):
        links = int(np.count_nonzero(self.readout))
        k = len(self.pairs)
        # Sign of each operand is mathematical content. Other operand bits
        # address a node. Size fields and all biases are paid.
        return dict(definitions=k, depth=self.depth, adds=self.additions,
                    graph_bits=48+16*len(self.bias)+15*(links+2*k),
                    math_bits=32*len(self.bias)+links+2*k,
                    definition_bits=32*k, bytes=6+6*len(self.bias)+2*links+4*k)


@dataclass
class SumNetwork:
    layers: tuple
    divisor: int

    def restore(self):
        return DenseReLU(tuple(layer.weights() for layer in self.layers),
                         tuple(layer.bias.copy() for layer in self.layers),self.divisor)

    def logits(self,X):
        x = np.asarray(X)
        if x.ndim!=2 or x.shape[1]!=self.layers[0].n_inputs:
            raise ValueError("input shape")
        # Use dimensions alone to bound every partial sum.
        x = integer_input(x,[l.n_inputs for l in self.layers],
                          [l.bias for l in self.layers])
        for i,l in enumerate(self.layers):
            x = l.evaluate(x)
            if i+1 < len(self.layers):
                x = np.maximum(x,0)
        return x/self.divisor

    def code(self):
        return struct.pack("<4sBI",b"SGN1",len(self.layers),self.divisor)+b"".join(
            l.code() for l in self.layers)


def read_sums(blob):
    """Decode and validate ordering, support disjointness, arities and full extent."""
    pos = 0

    def take(count):
        nonlocal pos
        if pos+count>len(blob):
            raise ValueError("truncated signed graph")
        pos += count
        return blob[pos-count:pos]

    magic,size,divisor = struct.unpack("<4sBI",take(9))
    if magic!=b"SGN1" or not 1<=size<=32 or not divisor:
        raise ValueError("invalid graph header")
    layers = []
    budget = 4000000
    for _ in range(size):
        d,h,k = struct.unpack("<HHH",take(6))
        budget -= (d+k)*h
        if not d or not h or d+k>32767 or budget<0 or (layers and d!=len(layers[-1].bias)):
            raise ValueError("invalid graph dimensions")
        bias = np.frombuffer(take(h*4),"<i4").copy()
        pairs = tuple(struct.iter_unpack("<hh",take(4*k)))
        for i,(a,b) in enumerate(pairs,d):
            if not 1<=a<abs(b)<=i:
                raise ValueError("invalid backward reference")
        U = np.zeros((d+k,h),np.int8)
        for j in range(h):
            n, = struct.unpack("<H",take(2))
            refs = np.frombuffer(take(2*n),"<i2").astype(int)
            idx = abs(refs)-1
            if n and (idx[0]<0 or idx[-1]>=d+k or np.any(np.diff(idx)<=0)):
                raise ValueError("invalid output references")
            U[idx,j] = np.sign(refs)
        layer = SumLayer(d,pairs,U,bias)
        layer.weights()
        layers.append(layer)
    if pos!=len(blob):
        raise ValueError("trailing bytes")
    return SumNetwork(tuple(layers),divisor)


def _saving(count, derived, price, pricing):
    """Weighted words saved, including both operands of the new definition."""
    if pricing == "definitions":
        return count - 2*price
    operands = (2-derived) + derived*price
    return count*(operands-price) - operands


def _prune(state, price, pricing):
    """Undo overpriced leaf definitions in reverse order, renumber retained IDs."""
    U = state.readout.copy()
    d = state.n_inputs
    locked, keep = set(), []
    for j in reversed(range(len(state.pairs))):
        i = d+j
        pair = state.pairs[j]
        count = np.count_nonzero(U[i])
        derived = sum(abs(ref)>d for ref in pair)
        if i not in locked and (count < 2 or _saving(count,derived,price,pricing)<0):
            _inline(U,i,pair)
        else:
            keep.append(i)
            locked.update(abs(a)-1 for a in pair)
    ids = list(range(d))+keep[::-1]
    remap = {old+1:new+1 for new,old in enumerate(ids)}
    pairs = [(remap[a], remap[abs(b)]*(1 if b>0 else -1))
             for i in ids[d:] for a,b in [state.pairs[i-d]]]
    return pairs,U[ids]


def _best_pair(U, width, d, price, pricing):
    # (|u|.|v| +/- u.v)/2 counts agreeing and opposing output coefficients.
    V = U[:width].astype(np.float32)
    A = np.abs(V)
    any_sign = A @ A.T
    signed = V @ V.T
    scores = any_sign + np.abs(signed)
    scores[np.tril_indices(width)] = 0
    if pricing == "definitions" or price == 1 or width == d:
        i,j = divmod(int(scores.argmax()),width)
    else:
        # Within each type of pair, the largest count is optimal whenever
        # the saving can be nonnegative. Compare the three type winners.
        candidates = []
        for derived,(a,b,c,e) in enumerate(((0,d,0,d),(0,d,d,width),(d,width,d,width))):
            block = scores[a:b,c:e]
            u,v = divmod(int(block.argmax()),e-c)
            i,j = a+u,c+v
            n = int(scores[i,j])//2
            if n>=2:
                candidates.append((_saving(n,derived,price,pricing),n,-i,-j))
        if not candidates:
            return 0,0,1,0
        _,_,x,y = max(candidates)
        i,j = -x,-y
    return i,j,1 if signed[i,j]>=0 else -1,int(scores[i,j])//2


def _rewrite(state, price, nested, limit, pricing):
    pairs, U = _prune(state, price, pricing)
    d = state.n_inputs
    while len(pairs)<limit:
        i,j,sign,count = _best_pair(U,len(U) if nested else d,d,price,pricing)
        derived = int(i>=d)+int(j>=d)
        if count<2 or _saving(count,derived,price,pricing)<0:
            break
        hit = (U[i]!=0) & (U[i]==sign*U[j])
        if hit.sum()!=count:
            raise ArithmeticError("pair count mismatch")
        row = np.where(hit,U[i],np.int8(0))
        U[[i,j]] *= ~hit
        U = np.vstack([U,row])
        pairs.append((i+1,sign*(j+1)))
    return SumLayer(d,tuple(pairs),U,state.bias)


def write_sums(net, *, prices=(1.,), nested=True, max_definitions=144,
               pricing="definitions", staged=False):
    """Mine, expand, remine. Return the best neutral byte count, then fewest adds.

    The default makes one neutral pass. Pass prices=SHIFT to cycle.
    By default a price multiplies the cost of a two-word definition. With
    pricing="calls" it instead multiplies each signed reference to a learned
    primitive relative to each original input, including inside definitions.
    At equality prefer fewer adds. Staging opens the cap in equal increments.
    """
    prices = tuple(float(p) for p in prices)
    if (not net.ternary or not prices or any(p<0 or not np.isfinite(p) for p in prices)
            or not isinstance(max_definitions,int) or not 0<=max_definitions<=4096):
        raise ValueError("expected a ternary network, finite prices and bounded search")
    if pricing not in ("definitions","calls"):
        raise ValueError("unknown pricing")
    if pricing=="calls" and any(not 2**-16 <= p <= 2**16 for p in prices):
        raise ValueError("call prices must be in [2^-16, 2^16]")
    selected, traces = [], []
    budget = 4000000
    for w,b in zip(net.weights,net.biases):
        d = len(w)
        budget -= (d+max_definitions)*len(b)
        if d+max_definitions>32767 or budget<0 or d+max_definitions>2048:
            raise ValueError("layer exceeds pilot search bounds")
        state = SumLayer(d,(),w.copy(),b.copy())
        options = [state]
        for step,price in enumerate(prices,1):
            cap = max_definitions
            if staged:
                cap = (step*cap+len(prices)-1)//len(prices)
            state = _rewrite(state,price,nested,cap,pricing)
            if not np.array_equal(state.weights(),w):
                raise ArithmeticError("weight drift after rewrite")
            options.append(state)
        bills = [s.bill() for s in options]
        pick = min(range(len(options)),key=lambda i:(bills[i]["bytes"],bills[i]["adds"],i))
        selected.append(options[pick])
        traces.append(dict(pick=pick,steps=bills))
    result = SumNetwork(tuple(selected),net.divisor)
    if len(result.code()) != 9+sum(t["steps"][t["pick"]]["bytes"] for t in traces):
        raise ArithmeticError("graph bill mismatch")
    trace = dict(prices=prices, nested=nested, limit=max_definitions, layers=traces)
    if staged or pricing != "definitions":
        trace.update(pricing=pricing,staged=staged)
    return result,trace
