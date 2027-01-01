"""Single-source graph to math + graph, priced over an exact discrete path."""
from ctypes import CDLL, c_int
from dataclasses import dataclass
from functools import lru_cache
from math import comb, gcd
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

from packet import ADD, gamma, graph_bits, header, subset
from san.hasa.urhasa import Language, Op, learn
from san.hasa.urhasa.arithmetic import generators
from san.hasa.urhasa.terms import evaluate, extend

I = ndpointer(np.int32, flags="C_CONTIGUOUS")
B = ndpointer(np.uint8, flags="C_CONTIGUOUS")
LIB = CDLL(str(Path(__file__).with_name("pack.so")))
LIB.pack.argtypes = [c_int, c_int, B, I, I, I, I, I, c_int, I, I]
LIB.pack.restype = c_int
LIB.switches.argtypes = [c_int, B, I, c_int, I]
LIB.switches.restype = c_int


def ratio_set(w, equal_only):
    # Co-occurrence histogram. A pair needs at least two distinct partners.
    i, j = np.nonzero(w)
    hist = np.bincount(j*256+w[i,j], minlength=len(w)*256).reshape(-1, 256)
    weights = np.flatnonzero(hist.sum(axis=0))
    present = (hist[:,weights]>0).astype(np.int32)
    support = present.T @ present
    np.fill_diagonal(support, (hist[:,weights]>=2).sum(axis=0))
    ratios = set()
    for u, v in zip(*np.where(support >= 2)):
        a, b = int(weights[u]), int(weights[v])
        d = gcd(a,b)
        if a+b<=6*d and (not equal_only or a==b):
            ratios.add((a//d,b//d))
    return tuple(sorted(ratios, key=lambda z: (sum(z), z)))


@lru_cache(maxsize=64)
def synthesize(ratios):
    # Source is a bundle of observed parallel unit-weight connections.
    def bundle(a, b):
        return Op(f"bundle_{a}_{b}", 2, lambda x, y: sum([x]*(a-1)+[y]*b, x))
    source = Language("contacts", tuple(bundle(a,b) for a,b in ratios))
    writer = learn(source, ADD, symbols=generators, max_ops=5, budget=5000, rounds=4)
    if writer.missing:
        raise ArithmeticError(writer.missing)
    env = extend(ADD, writer.program.definitions)
    table = np.zeros((256,256), dtype=np.int32)
    for r, rule in enumerate(writer.program.rules):
        a, b = (evaluate(rule, z, env) for z in ((1,0), (0,1)))
        assert (a,b) == ratios[r]
        g = np.arange(1, 256//max(a,b)+1)
        g = g[g*max(a,b) <= 255]
        table[g*a,g*b] = (r+1)*256+g
    code = writer.encode()
    return gamma(len(ratios))+gamma(len(code))+code, table, writer


@lru_cache(maxsize=8)
def costs(n):
    choose = np.array([(comb(n,i)-1).bit_length() for i in range(n+1)], np.int32)
    row = choose + np.array([len(gamma(i+1)) for i in range(n+1)], np.int32)
    value = np.array([0]+[len(gamma(i)) for i in range(1,256)], np.int32)
    return choose, row, value


@dataclass
class Pathway:
    transposed: bool
    bank: str
    entries: np.ndarray
    targets: np.ndarray
    graph: np.ndarray
    math: np.ndarray
    ratios: tuple

    def best(self, weight):
        price = self.graph*weight+self.math
        i = int(np.argmin(price))
        return float(price[i]), int(self.math[i]), self.transposed, i

    def serialize(self, w, ids, count):
        raw = (w.T if self.transposed else w).copy()
        pieces = []
        if count:
            pieces.extend((self.bank, gamma(count)))
            for a,b,r,start,k,_,_ in self.entries[:count].tolist():
                data = self.targets[start:start+k][::-1]
                js = data//256
                gains = data%256
                assert np.all(raw[a,js] == gains*self.ratios[r][0])
                assert np.all(raw[b,js] == gains*self.ratios[r][1])
                raw[a,js] = raw[b,js] = 0
                pieces.extend((subset(len(w), [a,b]),gamma(r+1),gamma(k-1),subset(len(w),js)))
                pieces.extend(gamma(int(x)) for x in gains)
        math = "".join(pieces)
        graph = graph_bits(raw)
        if (len(math),len(graph)) != (self.math[count],self.graph[count]):
            raise ArithmeticError("packet/ledger mismatch")
        bits = str(int(self.transposed))+str(int(count>0))+math+graph
        bits += "0"*((-len(bits))%8)
        return header(ids)+int(bits,2).to_bytes(len(bits)//8, "big")


def path(matrix, transposed, equal_only=False):
    w = np.ascontiguousarray(matrix.T if transposed else matrix)
    n = len(w)
    if w.shape != (n,n) or not 2<=n<=4096 or w.dtype!=np.uint8:
        raise ValueError("need a 2..4096 square uint8 matrix")
    choose, row, value = costs(n)
    j, i = np.nonzero(w.T)
    degree = np.bincount(j, minlength=n)
    base = int(row[np.bincount(i,minlength=n)].sum()+value[w[i,j]].sum())
    capacity = int((degree @ (degree-1))//2)
    if capacity > 20000000:
        raise ValueError("co-occurrence budget exceeded")
    ratios = ratio_set(w, equal_only)
    entries = np.empty((len(i)//4,7),np.int32)
    targets = np.empty(len(i)//2,np.int32)
    bank = ""
    count = 0
    if ratios:
        bank, table, _ = synthesize(ratios)
        offset = np.r_[0, np.cumsum(degree)].astype(np.int32)
        count = LIB.pack(n, len(ratios), w, table, offset, i.astype(np.int32), choose, row,
                         capacity, entries, targets)
        if count<0:
            raise RuntimeError(f"C packing failed {count}")
    entries = entries[:count]
    g = base-np.r_[0, np.cumsum(entries[:,5])]
    m = np.r_[0, len(bank)+np.cumsum(entries[:,6])+
              np.array([2*i.bit_length()-1 for i in range(1,count+1)], dtype=np.int64)]
    return Pathway(transposed, bank, entries, targets, g, m, ratios)


def search(w, equal_only=False):
    return tuple(path(w, t, equal_only) for t in (False, True))


def select(paths, weight):
    if not np.isfinite(weight) or weight<0:
        raise ValueError("nonnegative finite graph price required")
    _, _, transposed, index = min(p.best(weight) for p in paths)
    return paths[int(transposed)], index
