"""Average a hidden orientation before transferring squared graph features.

The dense reference is restricted to small, connected, undirected graphs.
Passing this check is not a finite-precision eigenvalue certificate.
"""
import numpy as np


def features(basis, adjacency):
    """Given an entire orthonormal cluster, transfer rotation-invariant quantities."""
    u=np.asarray(basis,dtype=float)
    a=np.asarray(adjacency,dtype=float)
    n,k=u.shape
    if not k or a.shape!=(n,n) or not np.all(np.isfinite(a)) or not np.all(a>=0):
        raise ValueError("bad dimensions or edge weights")
    if not np.allclose(u.T@u,np.eye(k),rtol=0,atol=1e-9):
        raise ValueError("expected orthonormal basis")
    rows,cols=np.nonzero(a)
    d=a.sum(axis=1)
    if np.any(d<=0):
        raise ValueError("isolated vertex")
    scale=n/k
    energy=scale*np.einsum("ij,ij->i",u,u)
    diff=u[rows]-u[cols]
    local=np.bincount(rows,weights=a[rows,cols]*scale*np.einsum("ij,ij->i",diff,diff),minlength=n)/d
    return energy,local


def cluster(a, *, tol=1e-10, gap_floor=1e-7):
    """Small dense reference. Decline disconnected and ambiguous cases."""
    a=np.asarray(a,dtype=float)
    if (a.ndim!=2 or len(a)<2 or a.shape[1]!=len(a) or len(a)>512 or
        not np.array_equal(a.T,a) or not np.isfinite(a).all() or
        np.any(a<0) or np.any(np.diag(a)!=0) or not 0<tol<gap_floor):
        raise ValueError("expected a small symmetric loop-free graph and ordered tolerances")
    d=a.sum(1)
    if np.any(d<=0):
        raise ValueError("isolated vertex")
    w,v=np.linalg.eigh(np.eye(len(a))-a/np.sqrt(d[:,None]*d[None,:]))
    if w[1]<gap_floor:
        raise ValueError("unresolved first nontrivial eigenvalue")
    end=int(np.searchsorted(w,w[1]+tol,side="right"))
    if end<len(a) and w[end]-w[end-1]<gap_floor:
        raise ValueError("unresolved upper cluster boundary")
    return w[1],v[:,1:end]


def squared_prediction(parent, scale, basis):
    """Pointwise mean of (parent + scale * sqrt(n) * U theta)^2 over hidden unit theta."""
    u=np.asarray(basis,dtype=float)
    n,k=u.shape
    return np.square(parent)+np.square(scale)*(n/k)*np.einsum("ij,ij->i",u,u)
