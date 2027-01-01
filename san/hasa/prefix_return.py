"""Recover leading dyadic patterns on a graph and keep a paid frequency code.

The matched direct route is deliberately available to falsify a benefit of
translation. The grammar is supplied. Only the level and counts are learned.
"""
from dataclasses import dataclass
import heapq
import struct

import numpy as np

from .edge_program import Circuit, read_program
from .neural_archive import DenseReLU, _pack


@dataclass(frozen=True)
class Record:
    widths: tuple
    divisor: int
    words: np.ndarray

    def heads(self, b):
        return (self.words >> (23-b)) & ((256 << b)-1)


def direct_record(net):
    if not isinstance(net,DenseReLU) or net.ternary:
        raise ValueError("expected float32 network")
    return Record((len(net.weights[0]),) + tuple(map(len,net.biases)),net.divisor,
                  np.concatenate([np.vstack((w,b)).ravel() for w,b in
                                  zip(net.weights,net.biases)]).view(np.uint32))


def _paths(circuit):
    # EGP1 validation enforces one signed occurrence per port per sum
    # and sign consistency. Read the highest active plane and its children.
    c = circuit
    bank = np.zeros((len(c.nodes)+1,c.width),np.int8)
    for i,(parent,port) in enumerate(c.nodes,1):
        p = int(port)
        bank[i] = bank[parent]
        bank[i,abs(p)-1] = 1 if p > 0 else -1
    entries = bank[c.refs]
    if not len(entries):
        return np.zeros((c.width,c.refs.shape[1]),np.uint32)
    live = entries != 0
    first = c.low+len(entries)-1-np.argmax(live[::-1],axis=0)
    exponent = np.where(live.any(0), np.maximum(0,first+127), 0)
    power = c.low+np.arange(len(entries))[:,None,None]
    # Subnormals use the normal minimum scale with no implicit leading 1.
    offset = power - np.maximum(first,-126) + 23
    active = live & (offset >= 0) & (offset < 23)
    bits = np.left_shift(active.astype(np.uint32),np.clip(offset,0,22).astype(np.uint32))
    fraction = np.bitwise_or.reduce(bits,axis=0)
    sign = (entries < 0).any(0).astype(np.uint32)
    return ((sign << 31) | (exponent.astype(np.uint32) << 23) | fraction).T


def graph_record(blob):
    program = read_program(blob)
    if any(not isinstance(c,Circuit) for layer in program.layers for c in layer):
        raise ValueError("graph-only program required")
    widths = (program.inputs,) + tuple(layer[0].refs.shape[1] for layer in program.layers)
    words = np.concatenate([_paths(c).ravel() for layer in program.layers for c in layer])
    return Record(widths,program.divisor,words)


@dataclass(frozen=True)
class Book:
    b: int
    entries: tuple

    def header(self,n):
        return struct.pack("<4sHBH", b"PFX1",n,self.b,len(self.entries)) + b"".join(
            struct.pack("<HB",s,d) for s,d in self.entries)

    def table(self):
        widths = np.zeros(65536,np.uint8)
        codes = np.zeros(65536,np.uint32)
        pos = prev = 0
        for symbol,depth in self.entries:
            pos <<= depth-prev
            widths[symbol],codes[symbol] = depth,pos
            prev,pos = depth,pos+1
        return widths,codes


def fit(records,b):
    """Deterministic Huffman lengths with one escape, then canonical order."""
    if b not in range(5) or not records:
        raise ValueError("need records and a refinement level from 0 to 4")
    freq = np.bincount(np.concatenate([r.heads(b) for r in records]))
    heap = [(int(freq[key]),(int(key),)) for key in np.flatnonzero(freq)]
    heap.append((1,(65535,)))
    heapq.heapify(heap)
    depths = {s[0]:0 for _,s in heap}
    while len(heap)>1:
        x,a = heapq.heappop(heap)
        y,bundle = heapq.heappop(heap)
        joined = a+bundle
        for key in joined:
            depths[key] += 1
        heapq.heappush(heap,(x+y,joined))
    if max(depths.values())>32:
        raise ValueError("tree too deep")
    return Book(b,tuple(sorted(depths.items(), key=lambda kv:(kv[1],kv[0]))))


def _encode(r, b, widths, codes):
    h = r.heads(b)
    missing = widths[h] == 0
    escape = h[missing]
    h[missing] = 65535
    lengths = widths[h]
    labels = codes[h]
    # Breadth-first emission lets the reader decode a level at a time.
    planes = []
    for level in range(1,int(lengths.max())+1):
        active = lengths >= level
        planes.append(((labels[active] >> (lengths[active]-level)) & 1).astype(np.uint8))
    bits = np.concatenate(planes)
    tail = (r.words & ((1 << (23-b))-1)) | ((r.words >> 31) << (23-b))
    dims = struct.pack("<IB",r.divisor,len(r.widths)-1) + np.asarray(r.widths,"<u2").tobytes()
    return (dims + struct.pack("<I",len(bits)) + np.packbits(bits).tobytes()
            + _pack(escape,8+b) + _pack(tail,24-b))


def encode_collection(records,book):
    if (not 1 <= len(records) <= 65535 or sum(len(r.words) for r in records)>4_000_000):
        raise ValueError("invalid collection size")
    widths,codes = book.table()
    return book.header(len(records)) + b"".join(_encode(r,book.b,widths,codes) for r in records)
