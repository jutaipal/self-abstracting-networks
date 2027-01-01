"""Learner. Receives anonymous one-step data and a small number of anchors."""
from fractions import Fraction as F
from itertools import permutations
from functools import lru_cache

import numpy as np
from san.hasa.urhasa import Language, Op, UrHASA, Writer

GATE = 4e-5


def align(xs, ys):
    """Fit independent affine axes and a permutation from paired calibration."""
    x, y = np.array(xs), np.array(ys)
    trials = []
    for p in permutations(range(x.shape[1])):
        models = []
        for j, k in enumerate(p):
            a, b = np.linalg.lstsq(np.c_[x[:, k], np.ones(len(x))], y[:, j], rcond=None)[0]
            models.append((k, float(a), float(b)))
        err = float(np.max(np.abs(convert(x, models) - y)))
        trials.append((err, models))
    trials.sort()
    if trials[0][0] > GATE or trials[1][0] <= GATE:
        raise ValueError("ambiguous calibration")
    return trials[0][1], trials[1][0]


def convert(x, model):
    x = np.array(x)
    return np.stack([a*x[..., k]+b for k,a,b in model], axis=-1)


def infer(samples, model, rng=None):
    result = {}
    for name, data in samples.items():
        x, y = map(np.asarray, data["train"])
        v, z = map(np.asarray, data["validation"])
        if rng is not None:
            y = y[rng.permutation(len(y))]  # shuffle entire output vectors
        if model is not None:
            y, z = convert(y, model), convert(z, model)
        design = x.transpose(0, 2, 1).reshape(-1, x.shape[1])
        w, _, rank, _ = np.linalg.lstsq(design, y.ravel(), rcond=None)
        if rank != len(w):
            raise ValueError("insufficient independent probes")
        weights = tuple(F(float(a)).limit_denominator(24) for a in w)
        errors = [float(np.max(np.abs(np.einsum("nap,a->np", A, list(map(float, weights))) - Y)))
                  for A, Y in ((x,y), (v,z))]
        result[name] = dict(coef=list(map(str, weights)), errors=errors, pass_gate=max(errors)<=GATE)
    return result


def basis(n):
    return tuple(tuple(F(i==j) for i in range(n)) for j in range(n))


def language(name, fits):
    def make(symbol, data):
        w = tuple(map(F, data["coef"]))
        def apply(*xs):
            return tuple(sum(a*v for a,v in zip(w, col)) for col in zip(*xs))
        return Op(symbol, len(w), apply)
    return Language(name, tuple(make(s,f) for s,f in fits.items() if f["pass_gate"]))


def writers(left, right, ops=3):
    return UrHASA.fit(language("left",left), language("right",right), symbols=basis,
                      max_ops=ops, budget=6000, rounds=3)


def save_writer(writer):
    return dict(bits=writer.encode(), rules=writer.rules, missing=writer.missing,
                stages=[dict(bits=s.bits, attempts=s.attempts, exhausted=s.exhausted,
                             macros=s.program.definitions) for s in writer.history])


def load_writer(info, a, b):
    return Writer.decode(info["bits"], language("in",a), language("out",b), symbols=basis)


def signs(fits, anchor):
    groups = {}
    for name, data in fits.items():
        if data["pass_gate"]:
            groups.setdefault(tuple(data["coef"]), []).append(name)
    twins = [s for g in groups.values() if len(g)>1 for s in g]
    possible = [dict(zip(twins, p)) for p in permutations((False, True)) if len(twins)==2]
    narrowed = [a for a in possible if a.get(anchor[0]) == anchor[1]]
    if len(narrowed) != 1:
        raise ValueError("cannot ground the two action symbols")
    return dict(alternatives=possible, learned=narrowed[0])


def threshold(rows):
    """Find the simplest consistent scalar distance cut. Check with integer arithmetic."""
    for denominator in range(1, 25):
        for numerator in range(1, denominator+1):
            q = F(numerator, denominator)
            if all((abs(F(a)-F(b)) >= q) == flag for a,b,flag in rows):
                return str(q)
    return None


def chart(cut, native, n=11):
    """Minimum keys over a fixed grid. Infer the native one-key relation first.
    Each key contributes one complete bipartite subgraph. Enumerate maximal
    stars of vertex subsets, discard dominated edges, then solve exact cover.
    """
    pairs = [(i,j) for i in range(n) for j in range(i+1,n)]
    edges = [(i,j) for i,j in pairs if F(j-i, n-1) >= F(cut)]
    edgeset = set(edges)
    if len(native)!=9 or any(x==y for x,y in native if native[x,y]):
        raise ValueError("invalid native relation")
    opposite = [(x,y) for x,y in native if native[x,y]]
    if len(opposite)!=2 or opposite[0] != opposite[1][::-1]:
        raise ValueError("expected two opposite polarities and a wildcard")
    pos, neg = opposite[0]
    empty, = set(x for x,_ in native) - {pos,neg}
    alternatives = {}
    for m in range(1, 1<<n):
        left = [i for i in range(n) if m >> i & 1]
        right = [j for j in range(n) if all((min(i,j),max(i,j)) in edgeset for i in left)]
        if not right:
            continue
        key = [pos if i in left else neg if i in right else empty for i in range(n)]
        mask = sum(1<<h for h,(i,j) in enumerate(edges) if native[key[i],key[j]])
        alternatives.setdefault(mask, key)
    keep = [m for m in alternatives if not any(m!=r and (m|r)==r for r in alternatives)]
    @lru_cache(None)
    def solve(todo):
        if not todo:
            return ()
        first = todo & -todo
        return min(((m,)+solve(todo & ~m) for m in keep if m & first), key=lambda z:(len(z),z))
    chosen = solve((1<<len(edges))-1)
    return dict(keys=[alternatives[m] for m in chosen], masks=chosen,
                candidates=len(alternatives), maximal=len(keep), edges=edges)
