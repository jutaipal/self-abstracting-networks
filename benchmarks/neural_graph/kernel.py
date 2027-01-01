"""Time only checked inference with prepared plans, not mining or compilation."""
import ctypes as ct
from pathlib import Path

import numpy as np

from san.hasa import read_sums
from san.hasa.neural_archive import integer_input


def prepare(so, graph, X):
    graph = read_sums(graph.code())
    dll = ct.CDLL(str(Path(so).resolve()))
    call = dll.run_layer
    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags="C_CONTIGUOUS, ALIGNED")
    call.argtypes = [ptr(np.int64),ptr(np.int64),ptr(np.int16),ptr(np.int32)]+[ct.c_int]*6
    call.restype = ct.c_int
    widths = [l.n_inputs for l in graph.layers]
    X = integer_input(X,widths,[l.bias for l in graph.layers])
    if X.ndim!=2 or X.shape[1]!=widths[0] or len(X)>2**30:
        raise ValueError("invalid kernel input")
    bank = np.empty((widths[0]+len(graph.layers[0].pairs),len(X)),dtype=np.int64)
    bank[:widths[0]] = X.T
    args = []
    for i,l in enumerate(graph.layers):
        h = len(l.bias)
        extra = 0 if i+1==len(widths) else len(graph.layers[i+1].pairs)
        dst = np.empty((h+extra,len(X)),dtype=np.int64)
        terms = np.frombuffer(l.code()[6+4*h:],dtype="<i2").astype(np.int16,copy=True)
        args.append((bank,dst,terms,l.bias,l.n_inputs,len(l.pairs),h,len(X),len(terms),
                     int(i+1<len(widths))))
        bank = dst

    def infer():
        for row in args:
            status = call(*row)
            if status:
                raise ValueError("kernel status %d" % status)
        return bank.T/graph.divisor
    return infer
