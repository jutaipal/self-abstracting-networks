"""Optional per-example margin guard for FPG1 programs.

The returned class is relative to the source used to create a trusted sidecar.
A negative class means defer. Only score ordering is covered, not calibration.
Assumes ordinary IEEE binary32 operations (no reduced-precision tensor math)
and binary64 for the diagnostic. See the experiment report for the derivation.
"""
from __future__ import annotations

import hashlib
import numpy as np

from .float_primitives import relative_error


def _bound(a):
    """Upper estimate via the smaller Gram matrix's maximum absolute row sum."""
    small = a if a.shape[0]<=a.shape[1] else a.T
    gram = small @ small.T
    # Envelope for rounding of the Gram entries and absolute row sums.
    # At most 65534 terms per entry and 255 rows. Each absolute dot-product
    # sum is bounded by the squared Frobenius norm.
    return np.sqrt(np.max(np.abs(gram).sum(axis=1))+1.e-7*np.sum(a*a))


def _id(g):
    return b"FPGC"+hashlib.sha256(g.code()).digest()


def make_class_guard(net,g):
    """Build 36 + 24*depth bytes of trusted bounds tied to one graph."""
    if net.ternary or not np.isfinite(relative_error(net,g)):
        raise ValueError("expected an ordinary comparable network")
    bounds = []
    for source,l in zip(net.weights,g.layers):
        # The real coefficient is a product of two binary32 numbers. Their
        # product fits exactly in binary64, before rounding by expand().
        w = source.astype(float)
        v = l.literal.astype(float)
        ids,_ = l.layout()
        a = l.amplitude.astype(float)
        b = a*l.slope[ids]
        flip = l.kind[ids]==3
        v[l.pair[ids],l.target,0] = np.where(flip,b,a)
        v[l.pair[ids],l.target,1] = np.where(flip,a,b)
        v = v.transpose(0,2,1).reshape(w.shape)
        bias = l.bias.astype(float)
        if max(np.max(abs(t)) for t in (w,v,bias,l.amplitude) if t.size)>1.e6:
            raise ValueError("outside guard parameter range")
        t = (2*len(w)+10)*2.**-24
        gamma = t/(1.-t)
        p = _bound(w)+gamma*np.linalg.norm(w)
        q = _bound(w-v)+gamma*(np.linalg.norm(w)+np.linalg.norm(v))
        r = 2*gamma*np.linalg.norm(bias)+1.e-24
        bounds.append((p,q,r))
    return _id(g)+(np.asarray(bounds,dtype="<f8")*(1.+1.e-9)).astype("<f8").tobytes()


def guarded_classes(g,guard,X):
    """Return (class IDs or -1, compressed logits, score-error radii).

    Pass the guard from make_class_guard, from the same trusted source as
    the program. The digest identifies the program, not the sidecar's author.
    """
    if len(guard)!=36+24*len(g.layers) or guard[:36]!=_id(g):
        raise ValueError("wrong graph or sidecar")
    bounds = np.frombuffer(guard,dtype="<f8",offset=36).reshape(-1,3)
    if not np.isfinite(bounds).all() or np.any(bounds<0):
        raise ValueError("invalid bounds")
    x = np.asarray(X,dtype=np.float32)/np.float32(g.divisor)
    if x.ndim!=2 or x.shape[1]!=len(g.layers[0].literal)*2 or len(g.layers[-1].bias)<2:
        raise ValueError("expected input batch and at least two output classes")
    radius = np.zeros(len(x))
    for i,(l,(p,q,r)) in enumerate(zip(g.layers,bounds)):
        norm = np.linalg.norm(x.astype(float),axis=1)
        if not np.isfinite(norm).all() or np.any(norm+radius>1.e15):
            raise ValueError("outside guard activation range")
        radius = (p*radius+q*norm+r)*(1.+1.e-9)
        x = l.apply(x)
        if i+1<len(g.layers):
            x = np.maximum(x,0)
    if not np.isfinite(x).all():
        raise ArithmeticError("nonfinite scores")
    top = np.partition(x.astype(float),-2,axis=1)[:,-2:]
    safe = (top[:,1]-top[:,0])>(np.sqrt(2.)+1.e-10)*radius
    return np.where(safe,x.argmax(1),-1),x,radius
