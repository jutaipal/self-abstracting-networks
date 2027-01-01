"""Synthetic training source. Only velocities and tags go into the search."""
import csv
import gzip
import io
from pathlib import Path
import numpy as np


def masses(seed):
    if seed==76101:
        return np.array([1.,2.,5.])
    return np.exp(np.random.default_rng(seed+900).uniform(-1.2,1.2,3))


def generate(seed):
    m = masses(seed)
    rng = np.random.default_rng(seed)
    # Each AB/BC input is observed only once in the primary study.
    for i,j in [(0,1),(1,2),(0,0),(1,1),(2,2)]:
        a,b,n = rng.normal(size=(3,256,3))
        n /= np.linalg.norm(n,axis=1,keepdims=True)
        normal = n*np.sum((a-b)*n,axis=1,keepdims=True)
        for e in ([1.,.55] if i!=j else [1.]):
            impulse = (1+e)*normal/(1/m[i]+1/m[j])
            u,v = a-impulse/m[i],b+impulse/m[j]
            tag = "within" if i==j else ("elastic" if e==1. else "lossy")
            for row in np.column_stack((a,b,u,v)):
                yield [seed,tag,i,j,*row]


if __name__=="__main__":
    Path("out").mkdir(exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf,delimiter="\t",lineterminator="\n")
    writer.writerow(["seed","case","i","j",*(x+k for x in "abuv" for k in "xyz")])
    for s in range(76101,76109):
        writer.writerows(generate(s))
    Path("out/train.tsv.gz").write_bytes(gzip.compress(buf.getvalue().encode(),mtime=0))
