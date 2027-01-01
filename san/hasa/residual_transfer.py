"""Stand-alone coding of donor affine computations and progressive corrections.

A shared template is a tuple of {-1,1} matrices. Only its transmitted signs
are needed for inference. Each layer may also be coded locally, with the same
residual machinery. Float32 biases and input scaling are always exact.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

from .neural_archive import DenseReLU
from .neuron_alignment import HiddenOrder
from .primitive_transfer import TransferSession, learn_vocabulary

_HEADER = struct.Struct("<4sIBBBB")
_DEPTH = 4


def donor_template(donors):
    """Distill four retained rounds of donor computations to signed sums."""
    donors = tuple(donors)
    if not donors:
        raise ValueError("need donors")
    shapes = [w.shape for w in donors[0].weights]
    if any(m.ternary or m.divisor != donors[0].divisor or
           [w.shape for w in m.weights] != shapes for m in donors):
        raise ValueError("incompatible donors")
    book = learn_vocabulary(donors)
    expanded = []
    for net in donors:
        path = TransferSession(net,book)
        for _ in range(_DEPTH):
            graph = path.advance()
        expanded.append(graph.expand().weights)
    return tuple(np.where(np.mean(group,axis=0,dtype=float)>=0,1,-1).astype(np.int8)
                 for group in zip(*expanded))


def lattice(net, precision):
    """Integer targets independent of the method used to encode them."""
    if net.ternary or not isinstance(precision,(int,np.integer)) or not 0<=precision<=22:
        raise ValueError("expected float32 and precision in 0..22")
    out = []
    for w in net.weights:
        q = np.rint(w.astype(np.float64)*(1<<int(precision)))
        if np.max(np.abs(q)) >= 1<<23:
            raise ValueError("lattice outside the exact float32 domain")
        out.append(q.astype(np.int64))
    return tuple(out)


def rounded(net, precision):
    weights = tuple(q.astype(np.float32)*np.float32(2.**-int(precision))
                    for q in lattice(net,precision))
    return DenseReLU(weights,net.biases,net.divisor)


def split_residual(r):
    """Reversible integer average/detail pairs in adjacent input groups."""
    if r.ndim!=2 or r.dtype.kind!="i" or len(r)%16:
        raise ValueError("expected signed residuals with 16-input blocks")
    a = r.astype(np.int64,copy=False)
    detail = []
    for _ in range(_DEPTH):
        d = a[1::2]-a[::2]
        a = a[::2]+d//2
        detail.append(d)
    return (a,*reversed(detail))


def join_residual(bands, levels=4):
    """At levels=0 broadcast block means. Each added detail doubles resolution."""
    if len(bands)!=5 or levels not in range(5):
        raise ValueError("need one low band and four detail bands")
    a = bands[0]
    for i,d in enumerate(bands[1:]):
        if a.shape!=d.shape:
            raise ValueError("bad band dimensions")
        d = d if i<levels else np.zeros_like(d)
        left = a-d//2
        a = np.stack((left,left+d),axis=1).reshape(-1,a.shape[1])
    return a


def _packed(bits):
    return np.packbits(bits).tobytes()


def _plan(band):
    # Sign-magnitude Rice. k low bits are successive refinements, MSB first.
    x = np.abs(band.ravel())
    n = x.size
    widths = np.arange(int(x.max()).bit_length()+1)
    lengths = n*(widths+2)+(x[:,None]>>widths).sum(0)
    k = int(np.argmin(lengths))
    return 1+(int(lengths[k])+7)//8,k


def _write_band(band,k):
    r = band.ravel()
    m = np.abs(r)
    ends = np.cumsum((m>>k)+1)-1
    unary = np.zeros(ends[-1]+1,np.uint8)
    unary[ends] = 1
    planes = (m[None,:]>>np.arange(k-1,-1,-1)[:,None])&1
    return bytes([k])+_packed(np.concatenate((unary,r<0,planes.ravel())))


class _Reader:
    def __init__(self,blob):
        self.blob = memoryview(blob)
        self.pos = 0

    def take(self,n):
        if n<0 or n>len(self.blob)-self.pos:
            raise ValueError("truncated residual program")
        self.pos += n
        return self.blob[self.pos-n:self.pos]

    def field(self,fmt):
        return struct.unpack(fmt,self.take(struct.calcsize(fmt)))

    def bits(self,n):
        b = np.unpackbits(np.frombuffer(self.take((n+7)//8),np.uint8))
        if b[n:].any():
            raise ValueError("nonzero padding")
        return b[:n]

    def band(self,shape,planes):
        n = shape[0]*shape[1]
        k = self.take(1)[0]
        if k>26:
            raise ValueError("bad refinement width")
        # A valid optimal Rice stream never exceeds the k=26 candidate.
        cap = (n*28+7)//8
        buf = np.unpackbits(np.frombuffer(self.blob[self.pos:self.pos+cap],np.uint8))
        ones = np.flatnonzero(buf)[:n]
        if len(ones)!=n:
            raise ValueError("missing unary terminator")
        last = int(ones[-1])+1
        payload = self.bits(last+n*(k+1))
        sign = 1-2*payload[last:last+n].astype(np.int64)
        coarse = np.diff(ones,prepend=-1)-1
        tail = payload[last+n:].reshape(k,n)
        count = k if planes is None else min(planes,k)
        mag = (coarse<<k) + (1<<np.arange(k-1,k-count-1,-1)) @ tail[:count]
        return (mag*sign).reshape(shape)


def _patch(net,approx):
    chunks = []
    for w,v in zip(net.weights,approx.weights):
        delta = np.bitwise_xor(w.view(np.uint32),v.view(np.uint32)).astype("<u4")
        chunks.append(np.unpackbits(delta.view(np.uint8).reshape(-1,4),axis=1))
    return zlib.compress(_packed(np.concatenate(chunks).T),level=6)


def _restore(net,patch):
    n = sum(w.size for w in net.weights)
    dec = zlib.decompressobj()
    raw = dec.decompress(patch,4*n+1)
    if len(raw)!=4*n or not dec.eof or dec.unused_data:
        raise ValueError("invalid exact tail")
    planes = np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(32,n)
    delta = np.packbits(planes.T.copy(),axis=1).view("<u4").ravel()
    weights = []
    offset = 0
    for w in net.weights:
        v = delta[offset:offset+w.size].reshape(w.shape)
        weights.append((w.view(np.uint32)^v).view(np.float32))
        offset += w.size
    return DenseReLU(tuple(weights),net.biases,net.divisor)


def encode_residual(net,precision,template=None,order=None,*,layout="auto",exact=False):
    """Return self-contained bytes and a bill. Pass templates in the aligned frame."""
    if layout not in ("auto","direct","tree"):
        raise ValueError("unknown layout")
    aligned = order.apply(net) if order is not None else net
    targets = lattice(aligned,precision)
    widths = (len(targets[0]),*(w.shape[1] for w in targets))
    if any(w%16 for w in widths[:-1]) or any(w>255 for w in widths[1:-1]):
        raise ValueError("need 16-input blocks and hidden widths <= 255")
    block = order.code() if order is not None else b""
    if len(block)>255 or (template is not None and len(template)!=len(targets)):
        raise ValueError("incompatible metadata")
    flag = int(template is not None)+2*int(exact)
    head = _HEADER.pack(b"RTP1",int(net.divisor),len(targets),precision,len(block),flag)
    head += struct.pack("<"+"H"*len(widths),*widths)
    parts = [head,block]
    layers = []
    for j,(q,b) in enumerate(zip(targets,aligned.biases)):
        parts.append(b.astype("<f4").tobytes())
        r = q
        signs = b""
        gain = 0
        if template is not None:
            t = np.asarray(template[j])
            if t.shape!=q.shape or not np.all((t==1)|(t==-1)):
                raise ValueError("invalid template")
            t = t.astype(np.int64)
            gain = int(np.rint(np.mean(q*t)))
            r = q-gain*t
            signs = _packed(t<0)
            parts.extend((signs,struct.pack("<i",gain)))
        bands = split_residual(r)
        dl,dk = _plan(r)
        splits = [_plan(a) for a in bands]
        tl = sum(length for length,k in splits)
        tree = layout=="tree" or (layout=="auto" and tl<dl)
        chosen = list(zip(bands,splits)) if tree else [(r,(dl,dk))]
        parts.append(bytes([int(tree)]))
        for a,(length,k) in chosen:
            payload = _write_band(a,k)
            if len(payload)!=length:
                raise ArithmeticError("inconsistent Rice length")
            parts.append(payload)
        layers.append(dict(bias=b.nbytes,template=len(signs),gain=gain,
                           gain_bytes=4 if template is not None else 0,
                           layout="tree" if tree else "direct",
                           residual=1+(tl if tree else dl),direct=1+dl,tree=1+tl,
                           bands=[(a.size,length,k) for a,(length,k) in chosen],
                           energy=int(np.sum(q*q)),remaining=int(np.sum(r*r))))
    tail = b""
    if exact:
        patch = _patch(net,rounded(net,precision))
        tail = struct.pack("<I",len(patch))+patch
    blob = b"".join(parts)+tail
    bill = dict(header=len(head),order=len(block),tail=len(tail),layers=layers,bytes=len(blob))
    if len(blob)!=len(head)+len(block)+len(tail)+sum(
            a["bias"]+a["template"]+a["gain_bytes"]+a["residual"] for a in layers):
        raise ArithmeticError("inconsistent bill")
    return blob,bill


def decode_residual(blob,*,planes=None,levels=4,base_only=False):
    """Decode without donors. Optional prefix views use the full stream for framing."""
    if levels not in range(5) or (planes is not None and
                                  (not isinstance(planes,int) or planes<0)):
        raise ValueError("bad partial depth")
    src = _Reader(blob)
    magic,divisor,n,p,order_len,flag = _HEADER.unpack(src.take(_HEADER.size))
    if magic!=b"RTP1" or flag>3 or not 1<=n<=32 or p>22:
        raise ValueError("bad residual header")
    widths = src.field("<"+"H"*(n+1))
    if (not min(widths) or any(w%16 for w in widths[:-1])
            or any(w>255 for w in widths[1:-1])):
        raise ValueError("incompatible shape")
    order = HiddenOrder.decode(bytes(src.take(order_len)),widths[1:-1]) if order_len else None
    weights,biases = [],[]
    for a,b in zip(widths,widths[1:]):
        biases.append(np.frombuffer(src.take(4*b),"<f4").astype(np.float32))
        predictor = 0
        if flag&1:
            t = 1-2*src.bits(a*b).astype(np.int64).reshape(a,b)
            gain, = src.field("<i")
            if abs(gain)>=1<<23:
                raise ValueError("bad template gain")
            predictor = t*gain
        mode = src.take(1)[0]
        if mode==1:
            bands = [src.band((a//d,b),planes) for d in (16,16,8,4,2)]
            r = join_residual(bands,levels)
        elif mode==0:
            r = src.band((a,b),planes)
        else:
            raise ValueError("unknown layer mode")
        if base_only:
            r = np.zeros_like(r)
        weights.append((predictor+r).astype(np.float32)*np.float32(2.**-p))
    net = DenseReLU(tuple(weights),tuple(biases),divisor)
    if order is not None:
        net = order.inverse().apply(net)
    if flag&2:
        length, = src.field("<I")
        tail = src.take(length)
        if not base_only and planes is None and levels==4:
            net = _restore(net,tail)
    if src.pos!=len(blob):
        raise ValueError("trailing data")
    return net
