"""Shared deployment reader for a nested PFX1 archive. No fitting or test data."""
import struct
import numpy as np
from san.hasa.neural_archive import _pack, _unpack, DenseReLU
from san.hasa.prefix_reader import decode_collection


def forward(net, x, guard=0):
    """Use the same reduction in every batch. Optional per-output error envelope."""
    h = np.asarray(x, np.float32) / np.float32(net.divisor)
    if guard:
        err = np.zeros(h.shape)
        r = 2.**(-guard)
    for j, (w,b) in enumerate(zip(net.weights, net.biases)):
        if guard:
            # Bound the effect of omitted low bits and two rounded dot products.
            u = (len(w)+2)*2.**-24
            gamma = u/(1.-u)
            mag = abs(w.astype(float))
            mass = abs(h.astype(float)) @ mag + abs(b.astype(float))
            propagated = err @ mag
            full = (mass+propagated)*(1+r)
            err = 1.000001*(propagated+r*(mass+propagated)+gamma*(mass+full)+1.e-28)
        h = np.einsum('ij,jk->ik', h, w, optimize=False) + b
        if j+1 < len(net.weights):
            h = np.maximum(h,0)
    return h, err if guard else None


def unpack_graph(blob):
    buf = memoryview(blob)
    magic,n,p,f,b,k = struct.unpack_from('<4sHBBBH',buf)
    if magic!=b'BR01' or not 1<=n<=256 or b>4 or not b<=p<=f<=23:
        raise ValueError("graph header")
    book = struct.pack('<4sHBH',b'PFX1',1,b,k)+bytes(buf[11:11+3*k])
    buf = buf[11+3*k:]
    result = []
    for _ in range(n):
        cells, size = struct.unpack_from('<II',buf)
        if not 1<=cells<=4000000 or size>len(buf)-8:
            raise ValueError("graph dimensions")
        head, buf = bytes(buf[8:8+size]),buf[8+size:]
        top,buf = _unpack(buf,cells,p-b+1)
        tail = ((top >> (p-b)) << (23-b)) | ((top & ((1 << (p-b))-1)) << (23-p))
        length = (cells*(f-p)+7)//8
        if len(buf)<length:
            raise ValueError("short detail")
        detail,buf = buf[:length],buf[length:]
        net, = decode_collection(book+head+_pack(tail,24-b))
        if sum(w.size+v.size for w,v in zip(net.weights, net.biases))!=cells:
            raise ValueError("cell count")
        result.append((net,detail))
    if buf:
        raise ValueError("unused bytes")
    return result,p,f


def finer(net, detail, p, f):
    """Only called for a model with at least one flagged row."""
    blocks = [np.vstack((w,b)) for w,b in zip(net.weights,net.biases)]
    low,extra = _unpack(detail,sum(a.size for a in blocks),f-p)
    if extra:
        raise ValueError("unused precision")
    for a in blocks:
        a.view(np.uint32).reshape(-1)[:] |= low[:a.size] << (23-f)
        low = low[a.size:]
    return DenseReLU(tuple(a[:-1] for a in blocks),tuple(a[-1] for a in blocks),net.divisor)
