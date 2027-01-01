"""Predict adjacent matrices from a previously decoded middle matrix.

RCT1 stores B first for a three-affine-layer float32 MLP (A,B,C).
No hidden permutation, external dictionary or calibration examples.
"""
from __future__ import annotations

import struct

import numpy as np

from .neural_archive import DenseReLU
from .residual_transfer import (
    _HEADER, _Reader, _patch, _plan, _restore, _write_band,
    join_residual, lattice, rounded, split_residual,
)


def _validate(widths,p):
    if (len(widths)!=4 or min(widths)<1 or max(widths)>256 or
            any(w%16 for w in widths[:3]) or not 5<=p<=22):
        raise ValueError("RCT1 requires three layers of width <=256, 16-input groups, p=5..22")


def _recipe(sides,shuffle,gains):
    if sides not in (1,2,3) or not isinstance(shuffle,(int,np.integer)) or not 0<=shuffle<=198:
        raise ValueError("bad side mask or shuffle identifier")
    # Q5 context, feature shift 12, four fractional gain bits, maximum 31.
    head = bytes((5,12,4,31,sides,shuffle))
    if gains is None:
        return head
    if len(gains)!=2 or any(not isinstance(g,(int,np.integer)) or not 0<=g<=31 for g in gains):
        raise ValueError("need two bounded integer gains")
    return head+bytes(gains)


def _context(b,p,shuffle):
    # Round toward positive infinity on half ties. Perturb only the predictor.
    v = np.clip((b+(1<<(p-6)))>>(p-5) if p>5 else b,-127,127)
    if shuffle:
        rng = np.random.Generator(np.random.PCG64(98000+shuffle))
        if shuffle<=99:
            v = v[np.ix_(rng.permutation(len(v)),rng.permutation(v.shape[1]))]
        else:
            v = np.take_along_axis(v,np.argsort(rng.random(v.shape),axis=0,kind="stable"),axis=0)
    return np.tril(v@v.T,-1),np.tril(v.T@v,-1)


def _feature(dot,n,i):
    den = (n+2*i)*4096
    return np.clip((2*n*dot+den//2)//den,-32767,32767)


def _stats(x,h):
    return (x*h).sum(1),(h*h).sum(1)


def _gain(num,den):
    return np.clip((16*num+den//2)//np.maximum(den,1),0,31)


def _features(x,lower):
    return _feature(lower@x,len(x),np.arange(len(x))[:,None])


def fit_recipient_gains(networks,precision=11):
    """Optional pooled gains. Both bytes must travel with the model."""
    accum = [[0,0],[0,0]]
    for net in networks:
        a,b,c = lattice(net,precision)
        _validate((len(a),len(b),len(c),c.shape[1]),precision)
        for acc,x,m in zip(accum,(a.T,c),_context(b,precision,0)):
            h = _features(x,m)
            u,v = _stats(x,h)
            acc[0] += int(u.sum())
            acc[1] += int(v.sum())
    return tuple(max(0,min(31,(16*u+v//2)//max(1,v))) for u,v in accum)


def _encode_rows(x,lower,gain=None):
    # The matrix is strictly lower triangular. Prefix sums exclude row i.
    h = _features(x,lower)
    num,den = _stats(x,h)
    g = _gain(np.cumsum(num)-num,np.cumsum(den)-den) if gain is None else np.full(len(x),gain)
    return x-(h*g[:,None]+8)//16,g


def _decode_rows(residual,lower,gain=None):
    # Sequential inverse, independent of the vectorized forward projection.
    x = np.empty_like(residual)
    u = v = 0
    n = len(x)
    for i in range(n):
        g = min(31,max(0,(16*u+v//2)//max(1,v))) if gain is None else gain
        h = _feature(lower[i,:i]@x[:i],n,i)
        x[i] = residual[i]+(g*h+8)//16
        if gain is None:
            u += int(x[i]@h)
            v += int(h@h)
    return x


def _layer(r):
    parts = split_residual(r)
    plain,k = _plan(r)
    table = [_plan(t) for t in parts]
    lifted = sum(a for a,_ in table)
    use_tree = lifted<plain
    selected = zip(parts,table) if use_tree else [(r,(plain,k))]
    stream = bytes([int(use_tree)])+b"".join(_write_band(t,j) for t,(_,j) in selected)
    if len(stream)!=1+min(plain,lifted):
        raise ArithmeticError("layer cost mismatch")
    return stream,dict(bytes=len(stream),direct=1+plain,tree=1+lifted)


def _read_layer(reader,rows,cols):
    flag = reader.take(1)[0]
    if flag==0:
        return reader.band((rows,cols),None)
    if flag==1:
        return join_residual([reader.band((rows//s,cols),None) for s in (16,16,8,4,2)])
    raise ValueError("invalid residual mode")


def encode_recipient(net,precision=11,*,sides=3,gains=None,shuffle=0,exact=False):
    """Emit self-contained bytes and a rate breakdown. Default learns from decoded rows.

    sides=1 predicts A from B, sides=2 predicts C from B, sides=3 predicts both.
    shuffle=1..99 or 100..198 enables seeded null contexts for the experiment.
    """
    recipe = _recipe(sides,shuffle,gains)
    widths = (len(net.weights[0]),*(len(b) for b in net.biases))
    _validate(widths,precision)
    q = lattice(net,precision)
    head = _HEADER.pack(b"RCT1",net.divisor,3,precision,len(recipe),int(bool(exact)))
    head += struct.pack("<4H",*widths)
    parts = [head,recipe]
    book = _context(q[1],precision,shuffle)
    layers = [None]*3
    for j in (1,0,2):
        r = q[j]
        trace = []
        if j!=1 and (sides & (1 if j==0 else 2)):
            idx = j//2
            fixed = None if gains is None else gains[idx]
            residual,g = _encode_rows(r.T if j==0 else r,book[idx],fixed)
            r = residual.T if j==0 else residual
            trace = g.tolist()
        data,bill = _layer(r)
        bias = net.biases[j].astype("<f4").tobytes()
        parts.extend((bias,data))
        layers[j] = dict(**bill,bias=len(bias),gains=trace)
    tail = b""
    if exact:
        patch = _patch(net,rounded(net,precision))
        tail = struct.pack("<I",len(patch))+patch
    blob = b"".join(parts)+tail
    if len(blob)!=len(head)+len(recipe)+sum(t["bias"]+t["bytes"] for t in layers)+len(tail):
        raise ArithmeticError("standalone rate mismatch")
    return blob,dict(bytes=len(blob),header=len(head),recipe=len(recipe),
                     descriptor=recipe.hex(),layers=layers,tail=len(tail))


def decode_recipient(blob):
    """Decode in the recipient's original order from the byte string alone."""
    src = _Reader(blob)
    magic,divisor,count,p,n,exact = _HEADER.unpack(src.take(_HEADER.size))
    if magic!=b"RCT1" or count!=3 or exact>1 or n not in (6,8):
        raise ValueError("bad recipient header")
    widths = src.field("<4H")
    _validate(widths,p)
    desc = bytes(src.take(n))
    sides,shuffle = desc[4:6]
    gains = tuple(desc[6:]) if n==8 else None
    if desc!=_recipe(sides,shuffle,gains):
        raise ValueError("unknown prediction recipe")
    q,bias = [None]*3,[None]*3
    for j in (1,0,2):
        rows,cols = widths[j:j+2]
        bias[j] = np.frombuffer(src.take(cols*4),"<f4").astype(np.float32)
        r = _read_layer(src,rows,cols)
        if j==1:
            book = _context(r,p,shuffle)
        elif sides & (1 if j==0 else 2):
            idx = j//2
            fixed = None if gains is None else gains[idx]
            x = _decode_rows(r.T if j==0 else r,book[idx],fixed)
            r = x.T if j==0 else x
        if np.max(np.abs(r))>=1<<23:
            raise ValueError("invalid lattice result")
        q[j] = r
    weights = tuple(w.astype(np.float32)*np.float32(2.**-p) for w in q)
    net = DenseReLU(weights,tuple(bias),divisor)
    if exact:
        length, = src.field("<I")
        net = _restore(net,src.take(length))
    if src.pos!=len(blob):
        raise ValueError("trailing data")
    return net
