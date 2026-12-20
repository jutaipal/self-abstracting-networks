"""Exact bounded-memory signature batches; reference pilot, not speed optimised."""
import ctypes as ct
import os, subprocess, tempfile
from pathlib import Path
import numpy as np
import extension_fast as ref

with tempfile.TemporaryDirectory() as tmp:
    lib=Path(tmp)/'signature.so'
    subprocess.run([os.environ.get('CC','cc'),'-O3','-std=c11','-Wall','-Wextra','-Werror','-shared','-fPIC',str(Path(__file__).with_suffix('.c')),'-o',str(lib)],check=True)
    dll=ct.CDLL(str(lib))
I=ct.c_int64
P=ct.c_void_p
dll.deep_counts.argtypes=[P,I,P,ct.c_int,ct.c_int,P,ct.c_int,ct.c_int,I,P,ct.c_uint64,ct.c_uint64]
dll.deep_counts.restype=I

def deep_counts(a,emb,orders,width,buckets=16,cap=1<<20):
    a=ref.graph(a)
    p=np.ascontiguousarray(emb,dtype=np.int64)
    o=np.ascontiguousarray(orders,dtype=np.int64)
    rows,k=p.shape
    if not 1<=k<=15 or width not in (1,2) or p.min()<0 or p.max()>=len(a):
        raise ValueError('invalid parent')
    if o.ndim!=2 or o.shape[1]!=k or not np.array_equal(o[0],np.arange(k)) or not np.all(np.sort(o)==np.arange(k)):
        raise ValueError('invalid parent permutations')
    if max(rows,len(a),len(o)*k)>=2**31:raise OverflowError('graph too large')
    if buckets<1 or buckets&(buckets-1) or cap<1 or cap&(cap-1):
        raise ValueError('capacity and buckets must be powers of two')
    out={}
    keys=np.empty(cap,np.uint64)
    def count(bucket,buckets):
        m=dll.deep_counts(a.ctypes.data,len(a),p.ctypes.data,rows,k,o.ctypes.data,len(o),width,cap,keys.ctypes.data,bucket,buckets)
        if m==-1:raise MemoryError('signature histogram')
        if m==-2:
            if buckets>=1<<20:raise MemoryError('signature batch too large; increase capacity')
            count(bucket,buckets*2)
            count(bucket+buckets,buckets*2)
            return
        if m<0:raise RuntimeError('unexpected C status')
        values,counts=np.unique(keys[:m],return_counts=True)
        for v,c in zip(values.tolist(),counts.tolist()):
            x,y=divmod(v,1<<(2*k+2))
            key=(x,y) if y else (x,)
            if key in out:raise AssertionError('signature split across buckets')
            out[key]=c
    for bucket in range(buckets):count(bucket,buckets)
    return out

def test():
    import itertools
    import local_extension as le
    rng=np.random.default_rng(731)
    for i in range(30):
        a=rng.random((12,12))<.25
        np.fill_diagonal(a,False)
        a[:4,:4]=True
        np.fill_diagonal(a,False)
        emb=list(itertools.permutations(range(4)))
        orders=le.parent_orders(emb)
        for width in (1,2):
            expected=le.counts(le.enumerate_paths(a,emb,4,width=width))
            assert expected==ref.deep_counts(a,emb,orders,width)
            assert expected==deep_counts(a,emb,orders,width,buckets=4,cap=128)
    print('60 exact reference comparisons passed',flush=True)

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--test']:test()
    else:
        import local_extension
        ref.deep_counts=deep_counts
        local_extension.main()
