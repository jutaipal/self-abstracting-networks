"""Generate independent, blinded graph observations and numerical test cases."""
from itertools import product
from pathlib import Path
import csv
import gzip
import io
import json
import numpy as np

OUT = Path("out")
OUT.mkdir(exist_ok=True)
SEEDS = range(75101,75109)


def save(filename,rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    b = buf.getvalue().encode()
    (OUT/filename).write_bytes(gzip.compress(b,mtime=0) if filename.endswith(".gz") else b)


def dump(filename,content):
    (OUT/filename).write_text(json.dumps(content,indent=1,allow_nan=False)+"\n")


def ports(seed):
    rng = np.random.default_rng(seed)
    label = [f"v{i}" for i in rng.permutation(5)]
    u,v = rng.permutation(["j","k"]).tolist()
    observed = [(name,(label[a],label[b]),label[(a+sign*b)%5])
                for a,b in product(range(5),repeat=2) for name,sign in [(u,1),(v,-1)]]
    rng.shuffle(observed)
    return observed,(u,v)


def ring(n):
    # Pairs alternate around the loop. Coordinates are generated independently.
    return [(i,n+j) for i in range(n) for j in (i,(i+1)%n)]


def scramble(edges,ops,seed,flip=False):
    rng = np.random.default_rng(seed)
    count = 1+max(max(e) for e in edges)
    ids = rng.permutation(count).tolist()
    order = rng.permutation(len(edges)).tolist()
    result = []
    truth = np.zeros((count,len(edges)),int)
    for j,i in enumerate(order):
        a,b = edges[i]
        if flip and rng.integers(2):
            a,b = b,a
        truth[ids[a],j] = 1
        truth[ids[b],j] = -1
        ends = [(ids[a],ops[0]),(ids[b],ops[1])]
        if rng.integers(2):
            ends.reverse()
        result.append(ends)
    return result,order,truth


def layout(seed,n,ops):
    return scramble(ring(n),ops,seed*7+n)


def points(seed,n,count,collinear=False,outer=False):
    rng = np.random.default_rng(seed)
    factors = rng.uniform(.6,1.65,size=(count,3))
    if outer:
        factors[:,2] = rng.uniform(3.,10.,count)
    a = rng.uniform(-.8,-.2,size=(count,n,2))
    b = rng.uniform(.2,.8,size=(count,n,2))
    if collinear:
        a[:,:,1] = b[:,:,1] = 0.
    else:
        a[:,:,1],b[:,:,1] = rng.uniform(-1.,1.,(2,count,n))
    return factors,a,b


def distances(a,b,order):
    n = a.shape[1]
    r = np.column_stack([np.hypot(*(b[:,j-n]-a[:,i]).T) for i,j in ring(n)])
    return r[:,order]


def observe(seed,points,order,world):
    # Direct complex phase accumulation around the directed walk before
    # relabelling. No call to the discovery code or to its learned contrast.
    factors,a,b = points
    n = a.shape[1]
    rng = np.random.default_rng(seed)
    z = rng.uniform(-12.,12.,size=(len(a),2*n))
    trig = np.ones(len(a),complex)
    phase = []
    for j,(p,q) in enumerate(ring(n)):
        r2 = ((a[:,p]-b[:,q-n])**2).sum(axis=1)
        angle = factors.prod(axis=1)/(np.sqrt(r2) if world=="primary" else r2)
        value = np.exp(1j*angle)
        phase.append(np.angle(value*np.exp(1j*(z[:,p]-z[:,q]))))
        trig *= value if j%2==0 else value.conjugate()
    y = trig.real if world=="primary" else (trig*trig).real
    return np.array(phase).T[:,order],y
