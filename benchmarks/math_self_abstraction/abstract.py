"""Pool exact subforms after construction. Local definition search, exact one-call coding."""
import ctypes as ct
from itertools import combinations
from pathlib import Path
import numpy as np
from algebra import D, F, P

C = ct.CDLL(str(Path(__file__).with_name("price.so")))
C.score.argtypes = [ct.c_void_p]*4 + [ct.c_int]*4
C.score.restype = None
ZERO = np.zeros((1, 2, D), dtype=np.int64)


def score(x, m, mode, ids=None):
    """Price every residual, or the proposed subset of a prevalidated dictionary."""
    x = np.ascontiguousarray(x, dtype=np.int64)
    m = np.ascontiguousarray(m, dtype=np.int64)
    if (x.shape[1:] != (2, D) or m.shape[1:] != (2, D) or mode not in (0, 1, 2)
            or x.ndim != 3 or m.ndim != 3 or not len(m)):
        raise ValueError("invalid price inputs")
    if ids is not None:
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        if (ids.ndim != 2 or len(ids) != len(x) or ids.min() < 0 or ids.max() >= len(m)):
            raise ValueError("invalid dictionary reference")
    out = np.empty((len(x), len(m) if ids is None else ids.shape[1]), dtype=np.int16)
    C.score(x.ctypes.data, m.ctypes.data, None if ids is None else ids.ctypes.data,
            out.ctypes.data, len(x), out.shape[1], D, mode)
    return out


def candidates(x, mode):
    """Pool identical term pairs and extend to 3 or 4 terms with support >= 6."""
    keys = {}
    for side in ([0, 1] if mode == 2 else [mode]):
        coords = x[:, side]
        for size in (2, 3, 4):
            js = np.array(list(combinations(range(D), size)))
            vals = coords[:, js]
            rows, which = np.nonzero((vals != 0).all(axis=2))
            if not len(rows):
                continue
            records = np.column_stack([js[which], vals[rows, which]])
            # Compare whole records in compiled NumPy kernels.
            packed = records.view(np.dtype((np.void, records.strides[0]))).ravel()
            _, idx, counts = np.unique(packed, return_index=True, return_counts=True)
            for h in np.argsort(-counts, kind="stable")[:96]:
                if counts[h] < 6:
                    break
                term = records[idx[h]]
                v = np.zeros(D, dtype=np.int64)
                v[term[:size]] = term[size:]
                a, b = (v, v @ P) if side == 0 else (v @ F, v)
                if max(abs(a).max(), abs(b).max()) <= 10**7:
                    keys.setdefault(tuple(a), (a, b))
    return np.array(list(keys.values()), dtype=np.int64).reshape(-1, 2, D)


def header(lib, mode):
    # Two mode bits and five for library size.
    return int(7 + score(lib, ZERO, mode).sum()) if len(lib) else 7


def learn(x, mode):
    """Greedy new bodies, retain prefix with lowest joint codelength including pointers."""
    cand = candidates(x, mode)
    if not len(cand):
        return ZERO.copy(), []
    costs = score(x, cand, mode)
    bodies = score(cand, ZERO, mode).ravel().astype(np.int64)
    residual = score(x, ZERO, mode)
    best = int(residual.sum()) + 7
    order, trace = [], []
    keep, defs = 0, 7
    for k in range(1, min(31, len(cand)) + 1):
        gain = np.maximum(residual - costs, 0).sum(axis=0) - bodies
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        order.append(j)
        defs += int(bodies[j])
        residual = np.minimum(residual, costs[:, j:j+1])
        total = int(residual.sum()) + defs + len(x)*k.bit_length()
        trace.append([total, cand[j, 0].tolist()])
        if total < best:
            keep, best = k, total
    return np.concatenate([ZERO, cand[order[:keep]]]), trace


def optimal(x, lib, mode):
    return score(x, lib, mode).argmin(axis=1)


def bits(x, lib, mode, ids):
    widths = (len(lib)-1).bit_length()
    return score(x, lib, mode, ids[:, None]).ravel() + widths


def gamma(n):
    if n <= 0:
        raise ValueError("nonpositive gamma argument")
    return "0"*(n.bit_length()-1) + format(n, "b")


def word(v):
    nz = np.flatnonzero(v)
    return gamma(len(nz)+1) + "".join(format(i, "04b") + str(int(v[i]<0)) +
                                        gamma(abs(int(v[i]))) for i in nz)


def encode(x, lib, mode, ids):
    """Reference bitstream, accepting whole definitions and exact residuals."""
    k = len(lib)-1
    chunks = [format(mode, "02b"), format(k, "05b")]
    def emit(pair):
        if mode == 2:
            chunks.append(min("0"+word(pair[0]), "1"+word(pair[1]), key=len))
        else:
            chunks.append(word(pair[mode]))
    for body in lib[1:]:
        emit(body)
    for pair, i in zip(x, ids, strict=True):
        if k:
            chunks.append(format(int(i), "0%db" % k.bit_length()))
        emit(pair-lib[i])
    return "".join(chunks)


def decode(data, n):
    """Inline definitions and split every exception. No recogniser needed."""
    p = 0
    def get(width):
        nonlocal p
        p += width
        if p > len(data):
            raise ValueError("truncated")
        return int(data[p-width:p], 2) if width else 0
    def positive():
        z = 0
        while not get(1):
            z += 1
        return (1 << z) + get(z)
    mode, k = get(2), get(5)
    def form():
        side = get(1) if mode==2 else mode
        v = np.zeros(D, dtype=np.int64)
        for _ in range(positive()-1):
            j, sign = get(4), get(1)
            v[j] = (1-2*sign)*positive()
        return v @ F if side else v
    lib = [np.zeros(D, dtype=np.int64)] + [form() for _ in range(k)]
    a = np.array([lib[get(k.bit_length())] + form() for _ in range(n)])
    if p != len(data):
        raise ValueError("trailing bits")
    return a
