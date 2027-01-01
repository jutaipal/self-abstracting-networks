"""Reconstruct and run a CGM1 packet with no original adjacency or fitting code."""
from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

from san.hasa.urhasa import Language, Op
from san.hasa.urhasa.abstract import Code
from san.hasa.urhasa.terms import evaluate, extend


ADD = Language("sum", (Op("add", 2, lambda x, y: x+y),))


def ports(count):
    # The transmitted program only needs the arity of each slot.
    return Language("binary", tuple(Op(str(i), 2, lambda *_: None) for i in range(count)))


def fixed(x, width):
    if x < 0 or x >= (1 << width):
        raise ValueError("out-of-range code")
    return format(x, f"0{width}b") if width else ""


def gamma(n):
    if n <= 0:
        raise ValueError("positive integer required")
    return "0"*(n.bit_length()-1) + bin(n)[2:]


def subset(n, indices):
    rank = sum(comb(int(x), i) for i, x in enumerate(indices, 1))
    return fixed(rank, (comb(n, len(indices))-1).bit_length())


def header(ids):
    numeric = all(s.isdecimal() and str(int(s)) == s and int(s)<2**32 for s in ids)
    if numeric:
        raw = b"".join(int(s).to_bytes(4, "big") for s in ids)
    else:
        if any("\0" in s for s in ids):
            raise ValueError("NUL in identifier")
        raw = ("\0".join(ids)+"\0").encode()
    return b"CGM1"+len(ids).to_bytes(2, "big")+bytes([numeric])+raw


def graph_bits(w):
    pieces = []
    for row in w:
        js = np.flatnonzero(row)
        pieces.extend([gamma(len(js)+1), subset(len(w), js)])
        pieces.extend(gamma(int(v)) for v in row[js])
    return "".join(pieces)


class Reader:
    def __init__(self, data):
        self.s = "".join(format(x, "08b") for x in data)
        self.p = 0

    def take(self, n):
        self.p += n
        if self.p > len(self.s):
            raise ValueError("truncated packet")
        return self.s[self.p-n:self.p]

    def get(self, n):
        return int(self.take(n) or "0", 2)

    def gamma(self):
        start = self.p
        while not self.get(1):
            if self.p-start > 32:
                raise ValueError("gamma out of range")
        k = self.p-start-1
        return (1 << k) | self.get(k)

    def subset(self, n, k):
        if k > n:
            raise ValueError("invalid support size")
        bound = comb(n, k)
        rank = self.get((bound-1).bit_length())
        if rank >= bound:
            raise ValueError("invalid subset rank")
        result = [0]*k
        for i in range(k, 0, -1):
            lo, hi = i-1, n
            while lo+1 < hi:
                mid = (lo+hi)//2
                if binomial(mid, i) <= rank:
                    lo = mid
                else:
                    hi = mid
            result[i-1] = lo
            rank -= binomial(lo, i)
            n = lo
        return result


binomial = lru_cache(maxsize=240000)(comb)


@dataclass
class Model:
    ids: tuple
    transposed: bool
    residual: np.ndarray
    program: object
    factors: list

    def coefficients(self):
        if not self.factors:
            return []
        env = extend(ADD, self.program.definitions)
        return [tuple(evaluate(r, v, env) for v in ((1, 0), (0, 1)))
                for r in self.program.rules]

    def adjacency(self):
        a = self.residual.copy()
        ratios = self.coefficients()
        for i, k, rule, js, gains in self.factors:
            for row, scale in zip((i, k), ratios[rule], strict=True):
                if np.any(a[row, js]) or not 1 <= scale <= 255 or max(gains)*scale > 255:
                    raise ValueError("invalid or overlapping factor")
                a[row, js] = np.asarray(gains)*scale
        return a.T.copy() if self.transposed else a

    def apply(self, x):
        """Compute x @ W without materialising W. Use int64 for small integer probes."""
        x = np.asarray(x)
        if x.shape != (len(self.ids),):
            raise ValueError("need one coordinate per neuron")
        if x.dtype.kind in "biu":
            x = x.astype(np.int64)
        y = x @ (self.residual.T if self.transposed else self.residual)
        if self.factors:
            env = extend(ADD, self.program.definitions)
            for i, k, rule, js, gains in self.factors:
                t = self.program.rules[rule]
                if self.transposed:
                    z = x[js] @ np.array(gains)
                    y[i] += evaluate(t, (z, 0), env)
                    y[k] += evaluate(t, (0, z), env)
                else:
                    y[js] += evaluate(t, (x[i], x[k]), env)*np.array(gains)
        return y


def decode(data):
    if len(data)<7 or data[:4]!=b"CGM1" or data[6]>1:
        raise ValueError("invalid header")
    n = int.from_bytes(data[4:6], "big")
    if not 2 <= n <= 4096:
        raise ValueError("invalid size")
    p = 7
    ids = []
    for _ in range(n):
        if data[6]:
            ids.append(str(int.from_bytes(data[p:p+4], "big")))
            p += 4
        else:
            q = data.index(0, p)
            ids.append(data[p:q].decode())
            p = q+1
    if len(set(ids)) != n or p>len(data):
        raise ValueError("invalid identifiers")
    stream = Reader(data[p:])
    transpose = bool(stream.get(1))
    program, factors = None, []
    if stream.get(1):
        count = stream.gamma()
        if count>64:
            raise ValueError("too many rules")
        code = stream.take(stream.gamma())
        program = Code(ADD).decode(code, ports(count), ADD)
        if None in program.rules:
            raise ValueError("missing rule")
        for _ in range(stream.gamma()):
            i, k = stream.subset(n, 2)
            r = stream.gamma()-1
            if r >= count:
                raise ValueError("missing slot")
            js = stream.subset(n, stream.gamma()+1)
            gains = [stream.gamma() for _ in js]
            factors.append((i, k, r, js, gains))
    residual = np.zeros((n,n), dtype=np.uint8)
    for row in residual:
        js = stream.subset(n, stream.gamma()-1)
        row[js] = [stream.gamma() for _ in js]
    padding = (-stream.p) % 8
    if stream.get(padding) or stream.p != len(stream.s):
        raise ValueError("unexpected trailing data")
    return Model(tuple(ids), transpose, residual, program, factors)
