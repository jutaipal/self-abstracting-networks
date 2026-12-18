"""Exact same canonical word encoding as mini_ag/run.py (no neural dependency)."""
import numpy as np
from scipy import sparse
K,L,M=7,80,48; V=4**K; POW=4**np.arange(K-1,-1,-1)
def canon(x):
    z=x.copy(); r=np.zeros_like(z)
    for _ in range(K): r=4*r+3-z%4; z=z//4
    return np.minimum(x,r)
def matrix(x):
    a=canon(np.lib.stride_tricks.sliding_window_view(x,K,axis=1)@POW)
    z=sparse.csr_matrix((np.ones(a.size,dtype=np.float32),(np.repeat(np.arange(len(x)),a.shape[1]),a.ravel())),shape=(len(x),V));z.data[:]=1
    return z
