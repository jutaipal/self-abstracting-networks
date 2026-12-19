"""CPU kernels for local_extension. Compile once before starting Linux workers."""
import ctypes as ct
from pathlib import Path
import os, subprocess, tempfile
import numpy as np

with tempfile.TemporaryDirectory() as tmp:
    lib=Path(tmp)/'extension.so'
    subprocess.run([os.environ.get('CC','cc'),'-O3','-std=c11','-Wall','-Wextra','-Werror',
                    '-shared','-fPIC',str(Path(__file__).with_suffix('.c')),'-o',str(lib)],check=True)
    dll=ct.CDLL(str(lib))
I=ct.c_int64
P=ct.c_void_p
dll.switches.argtypes=[P,P,I,P,I,P,I]
dll.switches.restype=I
dll.signatures.argtypes=[P,I,P,I,I,P]
dll.signatures.restype=None

def graph(a):
    a=np.ascontiguousarray(a,dtype=bool)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or a.diagonal().any():
        raise ValueError('expected square loop-free graph')
    return a

def shuffle(a,mask,rng,steps):
    b=graph(a).copy()
    mask=np.ascontiguousarray(mask,dtype=bool)
    if mask.shape!=b.shape or not np.array_equal(mask,mask.T):
        raise ValueError('freeze mask must be symmetric and match graph')
    e=np.ascontiguousarray(np.argwhere(b),dtype=np.int64)
    if not len(e):return b,0
    draws=rng.integers(len(e),size=(steps,2),dtype=np.int64)
    count=dll.switches(b.ctypes.data,mask.ctypes.data,len(b),e.ctypes.data,len(e),draws.ctypes.data,steps)
    if count<0:raise MemoryError('edge index')
    return b,count

def extend(a,emb):
    if not len(emb):return {}
    a=graph(a)
    p=np.ascontiguousarray(emb,dtype=np.int64)
    if p.ndim!=2 or not 1<=p.shape[1]<=32 or p.min()<0 or p.max()>=len(a):
        raise ValueError('invalid embeddings or signature exceeds 64 bits')
    out={}
    for start in range(0,len(p),max(1,1048576//len(a))):
        block=p[start:start+max(1,1048576//len(a))]
        s=np.empty((len(block),len(a)),np.uint64)
        dll.signatures(a.ctypes.data,len(a),block.ctypes.data,len(block),p.shape[1],s.ctypes.data)
        rows,vs=np.nonzero(s)
        for r,v,key in zip(rows.tolist(),vs.tolist(),s[rows,vs].tolist()):
            out.setdefault(key,[]).append(emb[start+r]+(v,))
    return out

dll.histogram.argtypes=[P,I,P,I,ct.c_int,P]
dll.histogram.restype=None

def clique_counts(a,seeds,width):
    a=graph(a)
    p=np.ascontiguousarray(seeds,dtype=np.int64)
    if p.ndim!=2 or p.shape[1]!=4 or p.min()<0 or p.max()>=len(a) or width not in (1,2):
        raise ValueError('invalid clique arguments')
    h=np.zeros(1<<18,np.int64)
    dll.histogram(a.ctypes.data,len(a),p.ctypes.data,len(p),width,h.ctypes.data)
    return {((k>>10,k&1023) if k&1023 else (k>>10,)):int(h[k]) for k in np.flatnonzero(h).tolist()}
