"""Lossless on-disk programs for dense ReLU networks with a linear logit head.

Float32 weights and biases use x/divisor at the entrance. Ternary weights and
int32 biases use integer pixels and divide only the final logits. All arrays
are in input x output order. Archives include the dimensions and divisor.
"""
from __future__ import annotations

from dataclasses import dataclass
import lzma
import struct
import zlib

import numpy as np


@dataclass(frozen=True)
class DenseReLU:
    weights: tuple
    biases: tuple
    divisor: int = 1

    @property
    def ternary(self):
        return self.weights[0].dtype == np.int8

    def __post_init__(self):
        if not 1 <= len(self.weights) == len(self.biases) <= 32:
            raise ValueError("expected 1..32 layers")
        if not isinstance(self.divisor, (int, np.integer)) or not 1 <= self.divisor < 2**32:
            raise ValueError("invalid divisor")
        last = None
        types = (np.int8, np.int32) if self.ternary else (np.float32, np.float32)
        for w,b in zip(self.weights,self.biases):
            if w.ndim != 2 or min(w.shape) < 1 or max(w.shape) > 65535:
                raise ValueError("invalid matrix shape")
            if b.shape != (w.shape[1],) or last not in (None, w.shape[0]):
                raise ValueError("incompatible layers")
            if (w.dtype,b.dtype) != types or not (np.isfinite(w).all() and np.isfinite(b).all()):
                raise ValueError("expected finite float32 or int8/int32 parameters")
            if self.ternary and ((w < -1) | (w > 1)).any():
                raise ValueError("expected ternary weights")
            last = w.shape[1]

    def logits(self, X):
        x = np.asarray(X)
        if x.ndim != 2 or x.shape[1] != self.weights[0].shape[0]:
            raise ValueError("input shape")
        if self.ternary:
            x = integer_input(x, [w.shape[0] for w in self.weights], self.biases)
        else:
            x = np.asarray(x, dtype=np.float32)/np.float32(self.divisor)
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            x = x @ w + b
            if i+1 < len(self.weights):
                x = np.maximum(x,0)
        return x/self.divisor if self.ternary else x


def integer_input(X, widths, biases):
    if X.dtype.kind not in "iu" or not X.size:
        raise ValueError("nonempty integer inputs required")
    limit = max(abs(int(X.min())), abs(int(X.max())))
    if limit >= 2**63:
        raise OverflowError("input outside int64 range")
    for d,b in zip(widths,biases):
        limit = limit*d+max(abs(int(b.min())),abs(int(b.max())))
        if limit >= 2**63:
            raise OverflowError("cannot guarantee int64 accumulation")
    return X.astype(np.int64, copy=False)


def _pack(a, width):
    if not width:
        return b""
    bits = (np.asarray(a, dtype=np.uint32).reshape(-1,1) >> np.arange(width, dtype=np.uint32)) & 1
    return np.packbits(bits.reshape(-1),bitorder="little").tobytes()


def _unpack(buf, n, width):
    count = (n*width+7)//8
    if len(buf) < count:
        raise ValueError("truncated bit field")
    if not width:
        return np.zeros(n, np.uint32), buf
    raw = np.unpackbits(np.frombuffer(buf[:count],np.uint8),bitorder="little")
    if np.any(raw[n*width:]):
        raise ValueError("nonzero padding")
    a = raw[:n*width].reshape(n,width).astype(np.uint32)
    return a @ (np.uint32(1)<<np.arange(width,dtype=np.uint32)), buf[count:]


def _trits(w):
    v = np.pad(w.ravel()+1, (0,(-w.size)%5)).reshape(-1,5)
    return (v @ np.array([1,3,9,27,81])).astype(np.uint8).tobytes()


def _untrits(payload, n):
    v = np.frombuffer(payload, np.uint8)
    if len(v) != (n+4)//5 or (v >= 243).any():
        raise ValueError("invalid packed ternary array")
    a = ((v[:,None]//np.array([1,3,9,27,81]))%3).ravel()
    if np.any(a[n:]):
        raise ValueError("padding")
    return a[:n].astype(np.int8)-1


def _prefix_menu(w):
    """Rank high-bit prefixes. An all-ones call is followed by a literal escape."""
    values = np.ascontiguousarray(w).view(np.uint32).ravel()
    for width in (6,7,8,9,10,11,12,14,16):
        heads = values >> (32-width)
        freq = np.bincount(heads)
        order = np.argsort(-freq, kind="stable")[:np.count_nonzero(freq)]
        counts = np.cumsum(freq[order])
        for rank_bits in range(1,9):
            k = min(len(order), 2**rank_bits-1)
            missed = w.size-int(counts[k-1])
            body = (k*width+7)//8
            refs = (w.size*rank_bits+7)//8
            literals = (missed*width+7)//8 + (w.size*(32-width)+7)//8
            # Mode byte, width, index width, dictionary size.
            yield (4+body+refs+literals,body,refs,literals,width,rank_bits,k)
            if not missed:
                break


def _prefix_encode(w, spec):
    size,_,_,_,width,r,k = spec
    a = np.ascontiguousarray(w).view(np.uint32).ravel()
    heads = a >> (32-width)
    freq = np.bincount(heads)
    keys = np.argsort(-freq, kind="stable")[:k]
    index = np.full(len(freq),2**r-1,np.uint32)
    index[keys] = np.arange(k)
    ids = index[heads]
    blob = (bytes([3,width,r,k])+_pack(keys,width)+_pack(ids,r)
            +_pack(heads[ids==2**r-1],width)+_pack(a,32-width))
    if len(blob) != size:
        raise ArithmeticError("prefix bill mismatch")
    return blob


def _prefix_decode(blob, n):
    if len(blob) < 3:
        raise ValueError("truncated palette")
    width,r,k = blob[:3]
    if not (1 <= width <= 16 and 1 <= r <= 8 and 1 <= k <= 2**r-1):
        raise ValueError("prefix dimensions")
    keys,blob = _unpack(blob[3:],k,width)
    ids,blob = _unpack(blob,n,r)
    mask = ids == 2**r-1
    if np.any(ids[~mask] >= k):
        raise ValueError("invalid prefix reference")
    lit,blob = _unpack(blob,int(mask.sum()),width)
    low,blob = _unpack(blob,n,32-width)
    if blob:
        raise ValueError("trailing prefix data")
    heads = np.empty(n,np.uint32)
    heads[mask] = lit
    heads[~mask] = keys[ids[~mask]]
    return ((heads << (32-width)) | low).view(np.float32)


def _header(net):
    widths = [net.weights[0].shape[0]] + [w.shape[1] for w in net.weights]
    return struct.pack("<4sBBI", b"SNR1", int(net.ternary), len(net.weights), net.divisor) + np.asarray(widths,"<u2").tobytes()


def _raw(w):
    return w.astype(w.dtype.newbyteorder("<"),copy=False).tobytes()


def _frame(net, payloads):
    return _header(net)+b"".join(struct.pack("<I",len(p))+p+_raw(b)
                                 for p,b in zip(payloads,net.biases))


def _general(net, kind):
    parts = []
    for w in net.weights:
        v = np.frombuffer(_raw(w),np.uint8)
        if kind == 1:
            v = v.reshape(-1,w.itemsize).T
        if kind == 2:
            v = np.packbits(np.unpackbits(v).reshape(w.size,-1).T)
        parts.append(bytes([kind])+v.tobytes())
    return _frame(net,parts)


def _wrap(body, mode):
    if mode == "raw":
        return b"R"+body
    if mode == "zlib":
        return b"Z"+zlib.compress(body,9)
    if mode == "xz":
        return b"X"+lzma.compress(body,preset=3)
    raise ValueError(mode)


def write_archive(net):
    """Return shortest complete byte string and the measured comparison.

    The fixed per-layer palette catalogue is repriced in both directions.
    No labels participate. The final decision charges the full byte count.
    """
    choices, trace = {}, []
    for kind,name in enumerate(("dense","shuffle","bitshuffle")):
        body = _general(net,kind)
        for mode in ("raw","zlib","xz"):
            choices[name+"_"+mode] = _wrap(body,mode)
    if net.ternary:
        body = _frame(net,[b"\x04"+_trits(w) for w in net.weights])
        prefix = "trits"
    else:
        payloads = []
        for w in net.weights:
            menu = list(_prefix_menu(w))
            path = []
            for price in (1.,.125,8.,.125,1.):
                best = min(menu,key=lambda x: (x[0]+(price-1)*x[1],x[0]))
                path.append([price,*best])
            if path[0] != path[-1] or path[1] != path[-2]:
                raise ArithmeticError("palette drift")
            trace.append(path)
            blob = _prefix_encode(w,path[0][1:])
            payloads.append(min(blob,b"\x00"+_raw(w),key=len))
        body = _frame(net,payloads)
        prefix = "palette"
    for mode in ("raw","zlib","xz"):
        choices[prefix+"_"+mode] = _wrap(body,mode)
    winner = min(choices,key=lambda k: len(choices[k]))
    selected = choices[winner]
    decoded = read_archive(selected)
    for a,b in zip(net.weights+net.biases,decoded.weights+decoded.biases):
        if a.shape != b.shape or _raw(a) != _raw(b):
            raise ArithmeticError("parameter drift")
    return selected, dict(method=winner, bytes={k:len(v) for k,v in choices.items()},
                          palette_trace=trace)


def read_archive(data):
    """Decode a small SNR1 model, rejecting incomplete or oversized archives."""
    cap = 64*1024**2
    mode,buf = data[:1],data[1:]
    if mode in (b"Z",b"X"):
        decoder = zlib.decompressobj() if mode == b"Z" else lzma.LZMADecompressor(memlimit=cap)
        buf = decoder.decompress(buf,cap+1)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("invalid compressed payload")
    elif mode != b"R":
        raise ValueError("unknown encoding")
    if not 10 <= len(buf) <= cap:
        raise ValueError("invalid archive size")
    magic,integer,depth,div = struct.unpack_from("<4sBBI",buf)
    if magic != b"SNR1" or integer > 1 or not 1 <= depth <= 32 or len(buf)<12+2*depth:
        raise ValueError("invalid header")
    widths = struct.unpack_from("<"+"H"*(depth+1),buf,10)
    buf = buf[12+2*depth:]
    W,B = [],[]
    dt = np.dtype("i1" if integer else "<f4")
    if min(widths)<1 or sum(i*j for i,j in zip(widths,widths[1:]))>4000000:
        raise ValueError("model size limit")
    for i,j in zip(widths,widths[1:]):
        n = i*j
        if len(buf)<5:
            raise ValueError("missing layer")
        size,kind = struct.unpack_from("<IB",buf)
        if size<1 or size+4+4*j>len(buf):
            raise ValueError("invalid layer size")
        blob = buf[5:4+size]
        if kind <= 2:
            if len(blob) != dt.itemsize*n:
                raise ValueError("wrong weight count")
            if kind == 1:
                blob = np.frombuffer(blob,np.uint8).reshape(dt.itemsize,n).T.tobytes()
            if kind == 2:
                bits = np.unpackbits(np.frombuffer(blob,np.uint8)).reshape(dt.itemsize*8,n)
                blob = np.packbits(bits.T).tobytes()
            a = np.frombuffer(blob,dt)
        elif kind == 3 and not integer:
            a = _prefix_decode(blob,n)
        elif kind == 4 and integer:
            a = _untrits(blob,n)
        else:
            raise ValueError("layer encoding mismatch")
        W.append(a.reshape(i,j).copy())
        B.append(np.frombuffer(buf,"<i4" if integer else "<f4",j,4+size).copy())
        buf = buf[4+size+4*j:]
    if buf:
        raise ValueError("trailing archive data")
    return DenseReLU(tuple(W),tuple(B),div)
