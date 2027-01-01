"""Opt-in H-ASA specialist. Reprice exact neural computations from ONE source.

No target language flag, paired example, stored inverse or observation fit.
See benchmarks/weighted_translation for the finite search and its limits.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
import struct

import numpy as np

from .edge_program import read_program
from .neural_archive import DenseReLU
from .types import PillarProposal


def _digits(a):
    """Exact ternary incidence tensor [power, port, output], 2 means minus."""
    frac, exp = np.frexp(np.abs(a))
    mant = np.ldexp(frac, 24).astype(np.int32)
    if not np.any(mant):
        return 0, np.zeros((1, *a.shape), np.uint8)
    # Remove powers of two from the mantissas to include subnormal values.
    trailing = np.frexp(mant & -mant)[1]-1
    low = int((exp - 24 + trailing)[mant != 0].min())
    high = int(exp[mant != 0].max())
    powers = np.arange(low, high, dtype=np.int32)[:, None, None]
    shift = powers - (exp-24)
    hits = ((mant >> np.clip(shift, 0, 24)) & 1) & (shift >= 0)
    return low, (hits * (1+(a < 0))).astype(np.uint8)


def _orders(present, k):
    """Optimal signed-sum prefix tries for all contiguous k-port windows.

    A final port j on subset S requires one new node per distinct restriction
    to S with nonzero j. Minimize this increment plus the optimum on S - j.
    """
    full = (1 << k)-1
    tables = {full: present.reshape((len(present),) + (3,)*k)}
    for s in range(full-1, 0, -1):
        add = (full ^ s) & -(full ^ s)
        tables[s] = tables[s | add].any(axis=1+(s & (add-1)).bit_count())
    costs = {0: np.zeros(len(present), np.int32)}
    last = np.zeros((full+1, len(present)), np.int8)
    for s in range(1, full+1):
        choices = [j for j in range(k) if (s >> j) & 1]
        table = tables[s]
        values = []
        for axis, j in enumerate(choices, 1):
            nz = table[(slice(None),)*axis + (slice(1, None),)]
            new = np.count_nonzero(nz.reshape(len(table), -1), axis=1)
            values.append(costs[s ^ (1 << j)] + new)
        last[s] = np.asarray(choices)[np.argmin(values, axis=0)]
        costs[s] = np.min(values, axis=0)
    return costs[full], last


def _extensions(digits):
    """Compute all circuit costs before seeing prices. No emitted graph templates."""
    planes, ports, outputs = digits.shape
    mask = np.zeros_like(digits)
    for k in range(1, min(5, ports)+1):
        n = ports+1-k
        mask = mask[:, :n]*3 + digits[:, k-1:]
        present = np.zeros((n, 3**k), bool)
        present[np.arange(n)[None, :, None], mask] = True
        cost, last = _orders(present, k)
        active = np.any(mask, axis=2)
        begin = np.argmax(active, axis=0)
        end = planes-np.argmax(active[::-1], axis=0)
        end[~np.any(active, axis=0)] = 0
        yield 6+2*cost+outputs*(end-begin), begin, end, last


def _circuit(low, digits, start, k, option):
    sizes, begin, end, last = option
    lo, hi = int(begin[start]), int(end[start])
    order, s = [], (1 << k)-1
    while s:
        j = int(last[s, start])
        order.append(j)
        s ^= 1 << j
    refs = np.zeros((hi-lo, digits.shape[2]), dtype=np.uint8)
    nodes = bytearray()
    for j in reversed(order):
        # Share nodes by (parent, signed edge), including nested sums.
        digit = digits[lo:hi, start+j]
        keys = refs.astype(np.int32)*3 + digit
        seen = np.zeros(3*256, bool)
        seen[keys] = True
        used = np.flatnonzero(seen & (np.arange(len(seen)) % 3 != 0))
        lookup = np.arange(len(seen))//3
        lookup[used] = len(nodes)//2 + np.arange(1, len(used)+1)
        new = np.column_stack((used//3, np.where(used % 3 == 1, j+1, -j-1)))
        nodes.extend(new.astype(np.uint8).tobytes())
        refs = lookup[keys].astype(np.uint8)
    blob = struct.pack("<BhHB", 128+k, low+lo, hi-lo, len(nodes)//2) + nodes + refs.tobytes()
    if len(blob) != sizes[start]:
        raise ArithmeticError("node count disagrees with serialized program")
    return blob


def _layer(a, wg, wm):
    low, digits = _digits(a)
    options = tuple(_extensions(digits))
    n, m = a.shape
    # Shortest path. Every edge consumes contiguous inputs, including the
    # constant port. Use integer prices for exact, reproducible tie-breaking.
    best = [(0, 0, 0, 0, False)]
    tested = 0
    for end in range(1, n+1):
        choices = []
        for k in range(1, min(127, end)+1):
            start = end-k
            score, size, g = best[start][:3]
            length = 1+4*k*m
            choices.append((score+wm*length, size+length, g, start, False))
            if k <= len(options):
                length = int(options[k-1][0][start])
                choices.append((score+wg*length, size+length, g+length, start, True))
        tested += len(choices)
        best.append(min(choices))
    parts, end = [], n
    while end:
        start, graph = best[end][3:]
        k = end-start
        if graph:
            part = _circuit(low, digits, start, k, options[k-1])
        else:
            part = bytes([k]) + a[start:end].astype("<f4").tobytes()
        parts.append(part)
        end = start
    return b"".join(reversed(parts)), tested, best[n][2]


@dataclass(frozen=True)
class Translation:
    blob: bytes
    graph_bits: int
    math_bits: int
    shared_bits: int
    score: float
    extensions: int


def translate(source, *, graph_weight=1., math_weight=1.):
    """Accept one DenseReLU or a self-contained EGP1 program, including mixed ones."""
    wg, wm = float(graph_weight), float(math_weight)
    if not all(isfinite(w) and w >= 0 for w in (wg, wm)) or wg == wm == 0:
        raise ValueError("need finite nonnegative prices with at least one positive")
    gn, gd = wg.as_integer_ratio()
    mn, md = wm.as_integer_ratio()
    net = source if isinstance(source, DenseReLU) else read_program(source).dense()
    if net.ternary:
        raise ValueError("this worker expects float32")
    if sum((len(w)+1)*len(b) for w,b in zip(net.weights, net.biases)) > 4_000_000:
        raise ValueError("model outside pilot limits")
    count = len(net.weights)
    parts = [struct.pack("<4sIHB", b"EGP1", net.divisor, len(net.weights[0]), count)]
    tested = g = m = 0
    for w, b in zip(net.weights, net.biases):
        a = np.vstack((w,b))
        if not np.isfinite(a).all() or np.any((a == 0) & np.signbit(a)):
            raise ValueError("expected finite weights without signed negative zero")
        if a.size > 100_000:
            raise ValueError("layer outside pilot limits")
        body, edges, graph = _layer(a, gn*md, mn*gd)
        tested += edges
        g += 8*graph
        m += 8*(len(body)-graph)
        parts.extend((struct.pack("<H", len(b)), body))
    blob = b"".join(parts)
    program = read_program(blob)
    fixed = 8*(11+2*count)
    if ((g,m,fixed) != (program.graph_bits, program.math_bits, program.shared_bits)
            or g+m+fixed != 8*len(blob)):
        raise ArithmeticError("partition bill disagrees with independent reader")
    back = program.dense()
    if net.divisor != back.divisor or any(a.tobytes() != b.tobytes() for a,b in zip(
            net.weights+net.biases, back.weights+back.biases)):
        raise ArithmeticError("parameter drift")
    score = fixed + wg*g + wm*m
    if not isfinite(score):
        raise ValueError("weighted cost overflow")
    return Translation(blob, g, m, fixed, score, tested)


class WeightedTranslationWorker:
    """Tier 2A specialist. Confirm one fixed logit of the compiled network.

    The normal gate receives actual bytes in bits. Prices guide only the inner
    search. Probes are for auditing a given computation, never for fitting.
    """
    role = "2A_symbolic_asa"

    def __init__(self, source, *, graph_weight=1., math_weight=1., logit=0):
        self.source = source
        self.prices = dict(graph_weight=graph_weight, math_weight=math_weight)
        self.logit = logit
        self.result = None

    def run(self, X_train, y_train, X_screen, y_screen, X_confirm, *, cycle_idx):
        self.result = None
        r = translate(self.source, **self.prices)
        frozen = read_program(r.blob).dense()
        index = self.logit
        if not 0 <= index < len(frozen.biases[-1]):
            raise ValueError("invalid logit")

        def predict(x):
            return frozen.logits(x)[:, index]

        self.result = r
        return PillarProposal(
            name=f"weighted_translation_c{cycle_idx}", role=self.role,
            pred_screen=predict(X_screen), pred_confirm=predict(X_confirm),
            predictor_fn=predict, n_params=0, struct_bits=8*len(r.blob),
            n_candidates_searched=r.extensions,
            provenance=dict(**self.prices, graph_bits=r.graph_bits, math_bits=r.math_bits,
                            shared_bits=r.shared_bits, weighted_score=r.score, logit=index,
                            sha256=sha256(r.blob).hexdigest()))
