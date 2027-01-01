"""Find additive collision observables. No simulator, test data or targets."""
from itertools import combinations_with_replacement
import gzip
import json
from pathlib import Path
import numpy as np

OUT = Path("out")
TERMS = [p for d in range(1,5) for p in combinations_with_replacement(range(3),d)]


def matrix(x):
    # Add the two outgoing feature blocks and subtract both incoming blocks.
    delta = np.zeros((len(x),3,len(TERMS)))
    for k,sign in enumerate((-1,-1,1,1)):
        tag = x[:,k%2].astype(int)
        vec = x[:,2+3*k:5+3*k]
        terms = np.column_stack([np.prod(vec[:,p],axis=1) for p in TERMS])
        delta[np.arange(len(x)),tag] += sign*terms
    return delta


def search(x):
    d = matrix(x)
    result = {}
    for degree in (0,1,2,3,4):
        cols = [i for i,t in enumerate(TERMS) if not degree or len(t)==degree]
        raw = d[:,:,cols].reshape(len(d),-1)
        scale = np.linalg.norm(raw,axis=0)
        assert np.all(scale>0.)
        _,s,vh = np.linalg.svd(raw/scale,full_matrices=False)
        vectors = vh[s<1e-10*s[0]]/scale
        item = dict(nullity=len(vectors),spectrum=s.tolist())
        if len(vectors):
            basis = np.linalg.qr(vectors.T,mode="reduced")[0].T
            item["basis"] = basis.tolist()
            # Flatten all null vectors across features to ask if one shared
            # type weight suffices. Invariant under orthogonal basis changes.
            flat = basis.reshape(len(basis),3,-1).transpose(1,0,2).reshape(3,-1)
            u,spec,_ = np.linalg.svd(flat,full_matrices=False)
            item["type_spectrum"] = spec.tolist()
            if spec[1]<1e-9*spec[0] and abs(u[0,0])>1e-10:
                item["weights"] = (u[:,0]/u[0,0]).tolist()
        result[str(degree)] = item
    return result


def features(x):
    i,j = x[:,:2].astype(int).T
    return np.column_stack([x[:,2:11],np.eye(3)[i]+np.eye(3)[j]])


def main():
    with gzip.open(OUT/"train.tsv.gz","rt") as f:
        raw = np.loadtxt(f,skiprows=1,dtype=str)
    learned = {}
    for seed in range(76101,76109):
        subset = raw[raw[:,0]==str(seed)]
        cases = {k:subset[subset[:,1]==k,2:].astype(float) for k in ("elastic","lossy","within")}
        x = cases["elastic"]
        assert set(map(tuple,x[:,:2]))=={(0,1),(1,2)}
        shuffled = x.copy()
        rng = np.random.default_rng(seed+300)
        for pair in (0,1):
            idx = np.flatnonzero(x[:,0]==pair)
            shuffled[idx,8:] = x[rng.permutation(idx),8:]
        cases["shuffle"] = shuffled
        noisy = x.copy()
        noisy[:,2:] += rng.normal(0,.001,size=x[:,2:].shape)
        cases["noisy"] = noisy
        fit = {k:search(c) for k,c in cases.items()}
        fit["regression"] = np.linalg.lstsq(features(x),x[:,11:],rcond=None)[0].tolist()
        learned[seed] = fit
        print(seed,[fit[k]["0"]["nullity"] for k in cases],fit["elastic"]["0"].get("weights"))
    (OUT/"basis.json.gz").write_bytes(gzip.compress(
        json.dumps(learned,separators=(",",":"),allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main()
