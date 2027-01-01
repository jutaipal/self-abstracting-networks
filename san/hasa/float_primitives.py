"""Executable sharing across outputs of an ordinary float32 ReLU network.

Each pair of input coordinates has a local vocabulary of directions. A call
consumes a float32 amplitude and an output index. Unmatched entries stay dense.
The source network is immutable throughout the price sweep.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
import zlib

import numpy as np

from .neural_archive import DenseReLU

CYCLE = (1., .5, 1., 2., 1.)
PENALTIES = tuple(np.geomspace(100., 1.e8, 25))


@dataclass
class PairLayer:
    # Uncovered coordinates in row-major (input pair, output, component) order.
    literal: np.ndarray
    bias: np.ndarray
    pair: np.ndarray
    kind: np.ndarray           # 0 sum, 1 difference, 2 x+m*y, 3 y+m*x
    slope: np.ndarray
    length: np.ndarray
    target: np.ndarray
    amplitude: np.ndarray

    def layout(self):
        owner = np.repeat(np.arange(len(self.pair)), self.length)
        free = np.ones((len(self.literal),len(self.bias)),bool)
        free[self.pair[owner],self.target] = False
        return owner,free

    def expand(self):
        owner,_ = self.layout()
        a = self.amplitude
        b = a*self.slope[owner]
        flip = self.kind[owner]==3
        W = self.literal.copy()
        W[self.pair[owner],self.target,0] = np.where(flip,b,a)
        W[self.pair[owner],self.target,1] = np.where(flip,a,b)
        return W.transpose(0,2,1).reshape(-1,len(self.bias)).copy()

    def apply(self, x):
        # CSR executes the actual calls. No expanded copy of W is multiplied.
        if not len(self.pair):
            return x @ self.expand()+self.bias
        from scipy.sparse import csr_matrix

        owner,free = self.layout()
        i,j = np.nonzero(free)
        d = x.shape[1]
        p = self.pair*2
        flip = self.kind==3
        left = x[:,p+flip]
        right = x[:,p+(~flip)]
        for tag in range(4):
            m = self.kind==tag
            if tag==0:
                left[:,m] += right[:,m]
            elif tag==1:
                left[:,m] -= right[:,m]
            else:
                left[:,m] += right[:,m]*self.slope[m]
        bank = np.concatenate((x,left),axis=1)
        rows = np.r_[j,j,self.target]
        cols = np.r_[2*i,2*i+1,d+owner]
        values = np.r_[self.literal[i,j,0],self.literal[i,j,1],self.amplitude]
        op = csr_matrix((values,(rows,cols)),shape=(len(self.bias),bank.shape[1]))
        return (op @ bank.T).T + self.bias

    def streams(self):
        header = struct.pack("<HB",len(self.bias),int(len(self.pair)>0))
        parts = [self.bias]
        if len(self.pair):
            _,free = self.layout()
            counts = np.bincount(self.pair,minlength=len(self.literal))
            header += counts.astype("u1").tobytes()
            header += np.column_stack((self.kind,self.length)).astype("u1").tobytes()
            header += self.target.astype("u1").tobytes()
            parts.extend((self.slope[self.kind>=2],self.amplitude,self.literal[free]))
        else:
            parts.append(self.literal)
        return header,b"".join(a.astype("<f4",copy=False).tobytes() for a in parts)


@dataclass
class PairNetwork:
    layers: tuple
    divisor: int

    def expand(self):
        return DenseReLU(tuple(l.expand() for l in self.layers),
                         tuple(l.bias.copy() for l in self.layers),self.divisor)

    def logits(self,X):
        x = np.asarray(X,dtype=np.float32)/np.float32(self.divisor)
        if x.ndim!=2 or x.shape[1]!=2*len(self.layers[0].literal):
            raise ValueError("input shape")
        for i,l in enumerate(self.layers):
            x = l.apply(x)
            if i+1<len(self.layers):
                x = np.maximum(x,0)
        if not np.isfinite(x).all():
            raise ArithmeticError("nonfinite network output")
        return x

    def streams(self):
        body = struct.pack("<4sIBH",b"FPG1",self.divisor,len(self.layers),
                           2*len(self.layers[0].literal))
        graph,math = zip(*(l.streams() for l in self.layers))
        return body+b"".join(graph),b"".join(math)

    def code(self, packed=False):
        graph,math = self.streams()
        data = struct.pack("<I",len(graph))+graph
        if not packed:
            return b"R"+data+math
        bits = np.unpackbits(np.frombuffer(math,np.uint8)).reshape(-1,32)
        return b"Z"+zlib.compress(data+np.packbits(bits.T).tobytes(),9)

    def bill(self):
        g,m = self.streams()
        n = sum(l.literal.size for l in self.layers)
        k = sum(len(l.pair) for l in self.layers)
        s = sum(int(np.sum(l.kind>=2)) for l in self.layers)
        c = sum(len(l.target) for l in self.layers)
        return dict(bytes=5+len(g)+len(m), graph_bytes=5+len(g), math_bytes=len(m),
                    definitions=k, learned=s, calls=c,
                    multiplies=n-c+s, additions=n-c+k)


def read_pairs(blob):
    """Decode the program itself. No original weights or training data required."""
    cap = 32*1024**2
    if blob[:1]==b"Z":
        dec = zlib.decompressobj()
        raw = dec.decompress(blob[1:],cap+1)
        if not dec.eof or dec.unused_data:
            raise ValueError("invalid compressed program")
    elif blob[:1]==b"R":
        raw = blob[1:]
    else:
        raise ValueError("unknown program")
    if not 15<=len(raw)<=cap:
        raise ValueError("size")
    size, = struct.unpack_from("<I",raw)
    if size<11 or 4+size>len(raw) or (len(raw)-4-size)%4:
        raise ValueError("invalid streams")
    graph,math = raw[4:4+size],raw[4+size:]
    if blob[:1]==b"Z":
        bits = np.unpackbits(np.frombuffer(math,np.uint8)).reshape(32,-1)
        math = np.packbits(bits.T).tobytes()
    magic,divisor,depth,d = struct.unpack_from("<4sIBH",graph)
    if magic!=b"FPG1" or not divisor or not 1<=depth<=32:
        raise ValueError("header")
    values = np.frombuffer(math,"<f4")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite parameter")
    gi,mi = 11,0

    def take(n):
        nonlocal gi
        if gi+n>len(graph):
            raise ValueError("graph truncated")
        gi += n
        return np.frombuffer(graph,"u1",count=n,offset=gi-n).astype(int)

    def floats(n):
        nonlocal mi
        if mi+n>len(values):
            raise ValueError("math truncated")
        mi += n
        return values[mi-n:mi].astype(np.float32)

    layers = []
    space = 4000000
    for _ in range(depth):
        lo,hi,mode = take(3)
        h = int(lo+256*hi)
        space -= d*h
        if d==0 or d%2 or not 1<=h<=255 or mode>1 or space<0:
            raise ValueError("shape or mode")
        p = d//2
        bias = floats(h)
        counts = take(p) if mode else np.zeros(p,int)
        if (mode and not counts.any()) or (counts>h//2).any():
            raise ValueError("group count")
        pair = np.repeat(np.arange(p),counts)
        kind,length = take(2*len(pair)).reshape(-1,2).T
        if np.any(kind>3) or np.any(length<2) or np.any(length>16):
            raise ValueError("group header")
        n = int(length.sum())
        target = take(n)
        if np.any(target>=h):
            raise ValueError("output index")
        slope = np.where(kind==1,-1.,1.).astype(np.float32)
        slope[kind>=2] = floats(int((kind>=2).sum()))
        if (np.abs(slope)>1).any():
            raise ValueError("unbounded slope")
        l = PairLayer(np.zeros((p,h,2),np.float32),bias,pair,kind,slope,length,
                      target,floats(n))
        _,free = l.layout()
        if free.sum()!=p*h-n:
            raise ValueError("overlapping calls")
        l.literal[free] = floats(2*(p*h-n)).reshape(-1,2)
        layers.append(l)
        d = h
    if gi!=len(graph) or mi!=len(values):
        raise ValueError("trailing data")
    return PairNetwork(tuple(layers),divisor)


def _literal(w,b):
    empty = np.empty(0,int)
    return PairLayer(w.reshape(-1,2,len(b)).transpose(0,2,1).copy(),b.copy(),
                     empty,empty,np.empty(0,np.float32),empty,empty,np.empty(0,np.float32))


def literal_pairs(net):
    if (net.ternary or any(len(w)%2 or w.shape[1]>255 for w in net.weights)
            or sum(w.size for w in net.weights)>4000000):
        raise ValueError("expected float32, even input widths and at most 255 outputs")
    return PairNetwork(tuple(_literal(w,b) for w,b in zip(net.weights,net.biases)),net.divisor)


def relative_error(net, candidate):
    """Frobenius error across all coefficients. Biases are copied verbatim."""
    dense = candidate.expand()
    if (net.divisor!=dense.divisor or len(net.weights)!=len(dense.weights)
        or any(a.shape!=b.shape or a.tobytes()!=b.tobytes()
               for a,b in zip(net.biases,dense.biases))
        or any(a.shape!=b.shape for a,b in zip(net.weights,dense.weights))):
        raise ValueError("different network layout, biases or divisor")
    num = sum(np.square(a.astype(float)-b).sum() for a,b in zip(net.weights,dense.weights))
    den = sum(np.square(a.astype(float)).sum() for a in net.weights)
    return float(np.sqrt(num/den)) if den else (0. if not num else float("inf"))


def _intervals(l):
    """Statistics for all contiguous intervals in the projective-angle order."""
    x,y = l.literal.astype(float).transpose(2,0,1)
    order = np.argsort(np.arctan2(y,x)%np.pi,axis=1,kind="stable")
    x,y = (np.take_along_axis(a,order,axis=1) for a in (x,y))
    h = x.shape[1]
    width = np.arange(2,min(h,16)+1)
    end = np.arange(h)[:,None]+width

    def sums(a):
        s = np.pad(a.cumsum(axis=1),((0,0),(1,0)))
        return (s[:,np.minimum(end,h)]-s[:,:-1,None]).transpose(1,0,2)

    a,b,c = sums(x*x),sums(x*y),sums(y*y)
    r = np.hypot(a-c,2*b)
    den = abs(a-c)+r
    slope = np.divide(2*b,den,out=np.zeros_like(b),where=den>0)
    learned = np.maximum(0.,(a+c-r)/2)
    unit = np.maximum(0.,(a+c)/2-abs(b))
    return order,width,end,learned,unit,slope,(c>a),(b<0)


def _paths(l,prices,penalty,unit_only):
    """Batched weighted interval scheduling. The zero option retains literals."""
    p,h,_ = l.literal.shape
    T = len(prices)
    if h<2:
        return [l]*T
    order,width,end,learned,unit,slope,flip,minus = _intervals(l)
    # A block of n pairs becomes n amplitudes and optionally one slope.
    # Each group adds n byte-sized output indices and two metadata bytes.
    saving = (4*prices[:,None,None]*width-(width+2))
    cost = penalty[:,None,None]
    path = np.zeros((h+1,T,p))
    decision = np.zeros((h,T,p),np.int8)
    for i in reversed(range(h-1)):
        k = min(h-i-1,len(width))
        best = saving[:,:,:k]-cost*unit[i,:,:k]
        if not unit_only:
            alt = saving[:,:,:k]-4*prices[:,None,None]-cost*learned[i,:,:k]
            take = alt>best
            best = np.maximum(best,alt)
        best += path[end[i,:k]].transpose(1,2,0)
        choice = best.argmax(axis=2)
        gain = np.take_along_axis(best,choice[:,:,None],axis=2)[:,:,0]
        use = gain>path[i+1]
        path[i] = np.maximum(gain,path[i+1])
        lengths = np.where(use,choice+2,0)
        if not unit_only:
            learned_choice = np.take_along_axis(take,choice[:,:,None],axis=2)[:,:,0]
            lengths = np.where(learned_choice,-lengths,lengths)
        decision[i] = lengths
    # Only charge the p count bytes when materializing this layer's library.
    cursor = np.where(path[0].sum(axis=1)[:,None]>p,0,h)+np.zeros((T,p),int)
    for i in range(h):
        decision[i][cursor!=i] = 0
        cursor += (cursor==i)*np.maximum(1,abs(decision[i]))
    out = []
    for choice in decision.transpose(1,2,0):
        pair,start = np.nonzero(choice)
        if not len(pair):
            out.append(l)
            continue
        signed = choice[pair,start].astype(int)
        length = abs(signed)
        idx = (start,pair,length-2)
        kind = np.where(signed<0,2+flip[idx],minus[idx].astype(int))
        m = np.where(signed<0,slope[idx],np.where(kind==1,-1.,1.)).astype(np.float32)
        ids = np.repeat(np.arange(len(pair)),length)
        offset = np.arange(len(ids))-(np.cumsum(length)-length)[ids]
        rows = pair[ids]
        target = order[rows,start[ids]+offset]
        x,y = l.literal[rows,target].astype(float).T
        swap = kind[ids]==3
        ratio = m[ids].astype(float)
        amp = (np.where(swap,y,x)+ratio*np.where(swap,x,y))/(1+ratio*ratio)
        if np.any(abs(amp)>np.finfo(np.float32).max):
            raise OverflowError("amplitude outside float32")
        literal = l.literal.copy()
        literal[rows,target] = 0
        out.append(PairLayer(literal,l.bias,pair,kind,m,length,target,amp.astype(np.float32)))
    return out


def pair_sweep(net, *, penalties=PENALTIES, prices=(1.,), unit_only=False):
    """Return one independently optimized graph per visit. The price sequence repeats."""
    base = literal_pairs(net)
    lam = np.asarray(tuple(penalties),float)
    r = np.asarray(tuple(prices),float)
    for a in (lam,r):
        if a.ndim!=1 or not 1<=len(a)<=128 or not np.all(np.isfinite(a) & (a>0)):
            raise ValueError("expected 1..128 finite positive values")
    r = np.resize(r,len(lam))
    energy = sum(np.square(w.astype(float)).sum() for w in net.weights)
    if not energy:
        return [base]*len(lam)
    if max(w.size for w in net.weights)*len(lam)>4000000:
        raise ValueError("split large sweeps into smaller batches")
    with np.errstate(over="raise",invalid="raise",divide="raise"):
        per_layer = [_paths(l,r,lam*(sum(w.size for w in net.weights)/energy),unit_only)
                     for l in base.layers]
    return [PairNetwork(group,net.divisor) for group in zip(*per_layer)]


def _nll(z,y):
    v = z.astype(float)
    return float(np.mean(np.logaddexp.reduce(v,axis=1)-v[np.arange(len(y)),y]))


def select_pairs(net, candidates, X, y, *, e=.01, nll_slack=.001):
    """Validation-only decision with dense fallback. No universal accuracy promise.

    Keep the shortest raw bytecode within e, preserving all validation classes
    and allowing at most nll_slack extra mean validation NLL in nats.
    """
    if not np.isfinite(e) or not np.isfinite(nll_slack) or min(e,nll_slack)<0:
        raise ValueError("invalid tolerance")
    y = np.asarray(y)
    z = net.logits(X)
    if (not len(z) or y.shape!=(len(z),) or y.dtype.kind not in "iu" or
            y.min()<0 or y.max()>=z.shape[1] or not np.isfinite(z).all()):
        raise ValueError("invalid validation set")
    base = literal_pairs(net)
    if not np.array_equal(base.logits(X),z):
        raise ArithmeticError("literal baseline changed logits")
    loss = _nll(z,y)
    trace = []
    winner = base
    key = (base.bill()["bytes"],0.)
    for g in candidates:
        err = relative_error(net,g)
        row = dict(**g.bill(),error=err,accepted=False)
        if e>0 and err<=e:
            got = g.logits(X)
            changed = int(np.count_nonzero(z.argmax(1)!=got.argmax(1)))
            delta = _nll(got,y)-loss
            ok = changed==0 and delta<=nll_slack
            row.update(changed=changed,delta_nll=delta,accepted=ok)
            if ok and (row["bytes"],err)<key:
                key = (row["bytes"],err)
                winner = g
        trace.append(row)
    return winner,trace
