"""Opt-in H-ASA conditional-slope selector for a three-edge 2 by 2 cross.

Each comparison holds one index fixed. Only for prespecified contrasts.
Block signs need independent symmetry for exact inference. A calendar effect
confounded with an assignment remains indistinguishable from that assignment.
"""
import math
import numpy as np

from san.guards.kraft import kraft_selection_bits
from .source_detector import designs


def _signed_sums(w):
    out = np.zeros(1)
    for v in w:
        out = np.concatenate((out-v, out+v))
    return out


def sign_probability(scores):
    """Two-sided sign-flip tail, including ties. At most 20 blocks here."""
    z = np.asarray(scores, dtype=float)
    if z.ndim != 1 or len(z) > 20 or not np.isfinite(z).all():
        raise ValueError("Expected up to twenty finite block scores")
    n = len(z)//2
    left, right = _signed_sums(z[:n]), np.sort(_signed_sums(z[n:]))
    cutoff = abs(z.sum()) - 1e-12*np.abs(z).sum()
    if cutoff <= 0:
        return 1.
    # Symmetry gives two disjoint tails. Count pairs without a 2^20 array.
    pos = np.sum(len(right)-np.searchsorted(right, cutoff-left, side="left"))
    return float(2*pos/(1 << len(z)))


def _edge(x, y, blocks):
    """Centered full-split and local slopes. A constant block has zero precision."""
    if len(x) < 3:
        return None
    x = x-x.mean()
    y = y-y.mean()
    info = x@x
    if info <= 0:
        return None
    beta = (x@y)/info
    err = y-beta*x
    start = np.arange(blocks)*len(x)//blocks
    # Aggregate consecutive rows in acquisition order, retaining empty bins.
    ids = np.repeat(np.arange(blocks), np.diff(np.r_[start, len(x)]))
    size = np.maximum(np.bincount(ids, minlength=blocks), 1)
    u = x-(np.bincount(ids, weights=x, minlength=blocks)/size)[ids]
    v = y-(np.bincount(ids, weights=y, minlength=blocks)/size)[ids]
    power = np.bincount(ids, weights=u*u, minlength=blocks)
    power[power <= 1e-24*info] = 0.
    cov = np.bincount(ids, weights=u*v, minlength=blocks)
    local = np.divide(cov, power, out=np.zeros_like(cov), where=power>0)
    return beta, info, err@err, len(x), local, power


def _contrast(part, axis, shared, blocks):
    s,d,x,y = part
    target, other = (s,d) if axis==0 else (d,s)
    mask = (other==shared)
    a,b = [_edge(x[m], y[m], blocks) for m in (mask & (target==0),mask & (target==1))]
    if a is None or b is None:
        return None
    total = a[5]+b[5]
    weight = np.divide(a[5]*b[5], total, out=np.zeros(blocks), where=total>0)
    return (a[0]-b[0], a[1]*b[1]/(a[1]+b[1]), a[2]+b[2], a[3]+b[3],
            weight*(a[4]-b[4]), int(np.sum(weight>0)))


def _evidence(stats):
    if any(t is None for t in stats):
        return dict(accepted=False, identifiable=False)
    proposal = stats[0][0]
    gains = []
    for estimate, info, rss, n, _, _ in stats[1:]:
        # Profiling a shared nuisance slope gives RSS(c) = RSS_min + I*(d-c)^2.
        null = rss + info*estimate**2
        alt = rss + info*(estimate-proposal)**2
        floor = max(null, alt)*np.finfo(float).eps
        gains.append(float(.5*n*math.log2(max(null,floor)/max(alt,floor))) if floor else 0.)
    bits = sum(gains)-kraft_selection_bits(4,1)-1.
    scores = np.concatenate([t[4] for t in stats])
    p = sign_probability(scores)
    replicate = min(gains)>0 and bits>0
    blocks = p<=2.**-14
    return dict(accepted=bool(replicate and blocks), identifiable=True,
                delta=[float(t[0]) for t in stats], information=[float(t[1]) for t in stats],
                usable_blocks=[t[5] for t in stats], split_bits=gains, net_bits=bits,
                p_sign=p, replicated=bool(replicate), blocks=bool(blocks))


def decide_matched(train, screen, confirm, n=2):
    """Return call, diagnostics and training-only coefficients. Keep each edge sorted.

    The full train design needs the same three distinct pairs as each later split.
    Missing slope support for a particular contrast precludes that call.
    The combined statistic is a diagnostic under dependence, not a causal test.
    """
    if n != 2:
        raise ValueError("Matched rule requires exactly two indices on each side")
    parts = (train, screen, confirm)
    assignment = None
    for s,d,x,y in parts:
        if any(v.ndim!=1 or len(v)!=len(x) for v in (s,d,x,y)):
            raise ValueError("Unaligned vectors")
        if any(v.dtype.kind not in "iu" or np.any((v<0)|(v>1)) for v in (s,d)):
            raise ValueError("Expected binary index arrays")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Nonfinite observations")
        cells = np.bincount(2*s.astype(int)+d.astype(int), minlength=4)>0
        if cells.sum()!=3 or (assignment is not None and not np.array_equal(cells,assignment)):
            return "unidentified",{},{}
        assignment = cells
    coeff = {}
    for name,a in designs(train,n).items():
        v,_,r,_ = np.linalg.lstsq(a,train[-1],rcond=None)
        if r < a.shape[1]:
            return "unidentified",{},{}
        coeff[name] = v
    detail = {}
    for axis, family in enumerate(("source","detector")):
        shared = int(assignment.reshape(2,2).all(axis=axis).argmax())
        stats = [_contrast(part,axis,shared,k) for part,k in zip(parts,(12,4,4))]
        detail[family] = _evidence(stats)
    chosen = [k for k,v in detail.items() if v["accepted"]]
    call = "both" if len(chosen)==2 else chosen[0] if chosen else "unresolved"
    return call,detail,coeff
