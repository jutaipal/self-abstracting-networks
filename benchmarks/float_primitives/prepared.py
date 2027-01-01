"""Separate timing follow-up. Exclude compilation, include input layout conversion."""
import ctypes as ct
import gzip
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.sparse import csr_matrix

from san.hasa import literal_pairs,read_archive,read_pairs
from benchmarks.neural_graph.pilot import time_call
from benchmarks.neural_graph.train import dataset
from .pilot import store


def prepare(g,so,n):
    """Return a fixed-batch callable with reusable workspace (single caller)."""
    g = read_pairs(g.code())
    if not 0<n<=2**30:
        raise ValueError("bad batch size")
    lib = ct.CDLL(str(Path(so).resolve()))
    fn = lib.run_layer
    f = np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS, ALIGNED")
    i = np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS, ALIGNED")
    fn.argtypes = [f,f,f,i,f,i,i,f]+[ct.c_int]*6
    fn.restype = ct.c_int
    sizes = [2*len(l.literal)+len(l.pair) for l in g.layers]+[len(g.layers[-1].bias)]
    banks = [np.empty((size,n),np.float32) for size in sizes]
    rows = []
    for r,l in enumerate(g.layers):
        owner,free = l.layout()
        d,h = 2*len(l.literal),len(l.bias)
        p,j = np.nonzero(free)
        v = np.r_[l.literal[p,j,0],l.literal[p,j,1],l.amplitude]
        matrix = csr_matrix((v,(np.r_[j,j,l.target],np.r_[2*p,2*p+1,d+owner])),
                            shape=(h,sizes[r]))
        swap = l.kind==3
        defs = np.column_stack((2*l.pair+swap,2*l.pair+(~swap),l.kind)).astype(np.int32)
        rows.append((banks[r],banks[r+1],l.bias,defs,l.slope,matrix.indptr,matrix.indices,
                     matrix.data,d,len(l.pair),h,n,len(v),int(r+1<len(g.layers))))
    width = rows[0][8]
    def infer(X):
        if X.shape!=(n,width):
            raise ValueError("input shape")
        banks[0][:width] = (np.asarray(X,dtype=np.float32)/np.float32(g.divisor)).T
        for args in rows:
            status = fn(*args)
            if status:
                raise ArithmeticError("kernel status %d" % status)
        if not np.isfinite(banks[-1]).all():
            raise ArithmeticError("nonfinite output")
        return banks[-1].T.copy()
    return infer


def run(root,so,out):
    models = json.loads(gzip.decompress((root/"frozen.json.gz").read_bytes()))["models"]
    x,_ = dataset()[0][2]
    left = np.zeros_like(x).reshape(-1,8,8)
    left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    results,timing = {},{}
    for idx,(key,model) in enumerate(models.items()):
        if model["permuted"]:
            continue
        with zipfile.ZipFile(root/(key+".zip")) as f:
            net = read_archive(f.read("source.snr"))
        with zipfile.ZipFile(root/(key+"_guard.zip")) as f:
            g = read_pairs(f.read("model.fpg"))
        literal = prepare(literal_pairs(net),so,len(x))
        compact = prepare(g,so,len(x))
        times = timing[key] = {}
        metrics = results[key] = []
        for X in (x,left.reshape(-1,64)):
            ref = net.logits(X)
            z = literal(X)
            y = compact(X)
            if y.tobytes()!=g.logits(X).tobytes():
                raise ArithmeticError("C and Python graph logits differ")
            np.testing.assert_allclose(z,ref,atol=5.e-5,rtol=0.)
            metrics.append(dict(c_delta=0.,dense_delta=float(abs(z-ref).max()),
                                dense_changes=int(np.sum(z.argmax(1)!=ref.argmax(1)))))
        methods = [("literal",literal),("compact",compact),("blas",net.logits)]
        for k,fn in methods[idx%3:]+methods[:idx%3]:
            times[k] = time_call(lambda:fn(x))
        print(key,[round(np.median(times[k])/1.e6,3) for k,_ in methods],flush=True)
    store(out/"prepared.json",results)
    store(out/"prepared_ns.json",timing)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
