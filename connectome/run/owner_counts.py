"""Exact C counting with canonical vertex-set ownership.

For a child vertex set, find all valid parent subsets and emit the union
of their extension signatures from the earliest subset alone. No
occurrence-level hash table or repeated signature batches are required.
The original engine is retained for tests.
"""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import extension_fast as ref

with tempfile.TemporaryDirectory() as tmp:
    lib = Path(tmp) / 'owner.so'
    subprocess.run([os.environ.get('CC', 'cc'), '-O3', '-std=c11',
                    '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                    str(Path(__file__).with_suffix('.c')), '-o', str(lib)], check=True)
    dll = ct.CDLL(str(lib))

P = ct.c_void_p
I = ct.c_int
dll.ownership_counts.argtypes = [P,I,I,P,I,P,P,P,P,I,I,ct.POINTER(P)]
dll.ownership_counts.restype = ct.c_int64
dll.free_counts.argtypes = [P]
dll.free_counts.restype = None
_cache = None

def prepare(emb, orders):
    """Compress complete automorphism orbits; keep incomplete orbits literal."""
    global _cache
    o = tuple(tuple(map(int, row)) for row in orders)
    if _cache is not None and _cache[0] is emb and _cache[1] == o:
        return _cache[2]
    if not len(emb):
        raise ValueError('empty parent')
    k = len(emb[0])
    identity = tuple(range(k))
    if not 1 <= k <= 15 or not o or o[0] != identity or any(tuple(sorted(q)) != identity for q in o):
        raise ValueError('invalid parent permutations')
    os = set(o)
    closed = all(tuple(x[i] for i in y) in os for x in os for y in os)
    groups = {}
    for row in emb:
        row = tuple(map(int, row))
        if len(row) != k or len(set(row)) != k:
            raise ValueError('invalid parent embedding')
        groups.setdefault(tuple(sorted(row)), set()).add(row)
    parents = sorted(groups)
    reps, full, offsets = [], [], [0]
    for p in parents:
        remaining = groups[p]
        while remaining:
            row = min(remaining)
            orbit = {tuple(row[i] for i in q) for q in o}
            complete = closed and orbit <= remaining
            reps.append(row)
            full.append(complete)
            remaining.difference_update(orbit if complete else (row,))
        offsets.append(len(reps))
    prepared = (np.asarray(parents, dtype=np.int64), np.asarray(reps,dtype=np.int64),
                np.asarray(offsets,dtype=np.int64), np.asarray(full,dtype=np.uint8),
                np.asarray(o,dtype=np.int64))
    _cache = emb, o, prepared
    return prepared

def deep_counts(a, emb, orders, width):
    a = ref.graph(a)
    p, e, offsets, full, o = prepare(emb,orders)
    ng,k = p.shape
    if p.min()<0 or p.max()>=len(a) or width not in (1,2):
        raise ValueError('invalid parent vertices or width')
    if max(ng,len(a),len(o)*k,len(e)) >= 2**31:
        raise OverflowError('graph too large')
    out = P()
    n = dll.ownership_counts(a.ctypes.data,len(a),k,p.ctypes.data,ng,
                             e.ctypes.data,offsets.ctypes.data,full.ctypes.data,
                             o.ctypes.data,len(o),width,ct.byref(out))
    if n<0:
        raise RuntimeError('ownership counts failed (status %d)' % n)
    try:
        if not n:return {}
        view = np.ctypeslib.as_array((ct.c_uint64 * (2*n)).from_address(out.value)).reshape(-1,2)
        result = {}
        for key,count in view.tolist():
            x,y = divmod(key,1<<(2*k+2))
            result[(x,y) if y else (x,)] = count
        return result
    finally:
        dll.free_counts(out)

if __name__ == '__main__':
    from owner_search import main
    main()
