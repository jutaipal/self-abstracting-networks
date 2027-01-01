"""Independent EGP1 reader and arithmetic interpreter. No search code."""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from .neural_archive import DenseReLU


@dataclass(frozen=True)
class Circuit:
    width: int
    low: int
    nodes: np.ndarray
    refs: np.ndarray

    def apply(self, ports):
        """Build signed sums once. Execute all output chains by doubling."""
        bank = np.empty((len(self.nodes)+1, len(ports)), dtype=np.float64)
        bank[0] = 0
        for i, (parent, signed) in enumerate(self.nodes, 1):
            p = int(signed)
            op = np.add if p > 0 else np.subtract
            op(bank[parent], ports[:, abs(p)-1], out=bank[i])
        y = np.zeros((self.refs.shape[1], len(ports)), dtype=np.float64)
        for row in self.refs[::-1]:
            y += y
            y += bank[row]
        return np.ldexp(y.T, self.low)

    def coefficients(self):
        # Expand on the basis without a dense input model. Each port is
        # allowed at most once along a sum path, with a consistent sign
        # across all nonzero digits of each coefficient.
        bank = np.zeros((len(self.nodes)+1, self.width), dtype=np.int8)
        for i, (parent, signed) in enumerate(self.nodes, 1):
            p = int(signed)
            if parent >= i or not 1 <= abs(p) <= self.width or bank[parent, abs(p)-1]:
                raise ValueError("invalid sum dependency")
            bank[i] = bank[parent]
            bank[i, abs(p)-1] = 1 if p > 0 else -1
        if np.any(self.refs > len(self.nodes)):
            raise ValueError("unknown root")
        digits = bank[self.refs]
        if np.any((digits > 0).any(0) & (digits < 0).any(0)):
            raise ValueError("mixed signs")
        powers = np.arange(len(digits)) + self.low
        # Check the span before conversion, even if a tiny bit would vanish
        # in float64 addition. Subnormals must lie on the 2**-149 grid.
        if len(digits):
            first = np.argmax(digits != 0, axis=0)
            last = len(digits)-1-np.argmax(digits[::-1] != 0, axis=0)
            if np.any((last-first >= 24) & (digits != 0).any(0)):
                raise ValueError("not a float32 significand")
        return np.ldexp(digits.astype(float), powers[:, None, None]).sum(0).T.astype(np.float32)


@dataclass(frozen=True)
class Program:
    layers: tuple
    divisor: int
    inputs: int
    graph_bits: int
    math_bits: int
    shared_bits: int

    def dense(self):
        terms = [np.ascontiguousarray(np.vstack([
            a.coefficients() if isinstance(a, Circuit) else a for a in layer]))
                 for layer in self.layers]
        return DenseReLU(tuple(t[:-1] for t in terms), tuple(t[-1] for t in terms), self.divisor)

    def logits(self, x):
        """Execute the graph directly, including the bias port, in float64."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.inputs or not np.isfinite(x).all():
            raise ValueError("invalid input")
        with np.errstate(over="raise", invalid="raise"):
            x = x / self.divisor
            for i, layer in enumerate(self.layers):
                ports = np.column_stack((x, np.ones(len(x))))
                y, start = None, 0
                for a in layer:
                    end = start + (a.width if isinstance(a, Circuit) else len(a))
                    part = ports[:, start:end]
                    z = a.apply(part) if isinstance(a, Circuit) else part @ a
                    y = z if y is None else y + z
                    start = end
                x = y if i+1 == len(self.layers) else np.maximum(y, 0)
        return x


def read_program(blob: bytes) -> Program:
    if not isinstance(blob, bytes) or len(blob) > 64*1024**2:
        raise ValueError("expected EGP1 bytes, at most 64 MiB")
    pos = 0

    def take(n):
        nonlocal pos
        pos += n
        if pos > len(blob):
            raise ValueError("truncated EGP1")
        return memoryview(blob)[pos-n:pos]

    magic, divisor, inputs, count = struct.unpack("<4sIHB", take(11))
    if magic != b"EGP1" or not inputs or not divisor or not 1 <= count <= 32:
        raise ValueError("invalid EGP1 header")
    layers = []
    n, g, m, cells = inputs, 0, 0, 0
    for _ in range(count):
        out, = struct.unpack("<H", take(2))
        cells += (n+1)*out
        if not out or cells > 4_000_000:
            raise ValueError("invalid or excessive layer size")
        layer, remaining = [], n+1
        while remaining:
            start = pos
            tag = take(1)[0]
            width = tag & 127
            if not 1 <= width <= remaining:
                raise ValueError("invalid group width")
            remaining -= width
            if tag & 128:
                low, span, k = struct.unpack("<hHB", take(5))
                if width > 5 or k >= 3**width or low < -149 or low+span > 128 or span*out > 4_000_000:
                    raise ValueError("invalid circuit dimensions")
                nodes = np.frombuffer(take(2*k), dtype=[("parent","u1"),("port","i1")])
                refs = np.frombuffer(take(span*out), dtype="u1").reshape(span, out)
                item = Circuit(width, low, nodes, refs)
                # Reject invalid programs before either execution path.
                item.coefficients()
                g += pos-start
            else:
                item = np.frombuffer(take(4*width*out), dtype="<f4").reshape(width, out)
                if not np.isfinite(item).all() or np.any((item == 0) & np.signbit(item)):
                    raise ValueError("invalid literal or negative zero")
                m += pos-start
            layer.append(item)
        layers.append(tuple(layer))
        n = out
    if pos != len(blob):
        raise ValueError("trailing EGP1 data")
    return Program(tuple(layers), divisor, inputs, 8*g, 8*m, 8*(11+2*count))
