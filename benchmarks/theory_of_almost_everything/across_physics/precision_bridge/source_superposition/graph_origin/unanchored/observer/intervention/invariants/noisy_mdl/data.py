"""Public records and task conventions. Each event carries four simultaneous ports."""
from itertools import combinations
from pathlib import Path
import csv
import gzip
import io
import numpy as np

STEP = 1e-5
ROOT = Path("out")
ROOT.mkdir(exist_ok=True)
SEEDS = range(76301,76309)
PAIRS = tuple(p for p in combinations(range(4),2) if p!=(0,2))
MODES = [("elastic",s) for s in (0.,.001,.01,.05,.15)]+[(name,.01) for name in ("lossy","shuffle","coupled")]


def save(name,rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = buf.getvalue().encode()
    (ROOT/name).write_bytes(gzip.compress(data,mtime=0) if name.endswith(".gz") else data)


def read(seed,part,mode,sigma):
    # Raw observations are compressed as clean channels and paired noise innovations.
    # Only this routine handles those arrays. The search sees quantized records.
    with np.load(ROOT/f"{part}{seed}.npz") as f:
        ij = f["ij"]
        x = f["incoming"]
        target = f["elastic" if mode=="shuffle" else mode]
        noise = f["noise"]
        geometry = f["geometry"]
    x = np.rint((x+sigma*noise[:,:4])/STEP)*STEP
    target = np.rint((target+sigma*noise[:,4:])/STEP)*STEP
    if mode=="shuffle":
        rng = np.random.default_rng(seed+{"fit":1000,"select":2000,"test":3000}[part])
        for pair in np.unique(ij,axis=0):
            mask = np.flatnonzero((ij==pair).all(axis=1))
            target[mask] = target[rng.permutation(mask)]
    y = x.copy()
    y[np.arange(len(x))[:,None],ij] = target
    return x,y,ij,geometry
