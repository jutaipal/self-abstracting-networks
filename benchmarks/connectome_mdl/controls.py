"""Whole-map nulls. Rerun synthesis, packing and orientation selection at each draw."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from search import LIB, search, select
from sources import load


def shuffled(w, kind, seed):
    rng = np.random.default_rng(seed)
    v = w.copy()
    i,j = np.nonzero(w)
    if kind == "counts":
        permutation = np.lexsort((rng.random(len(i)), i))
        v[i,j] = w[i,j[permutation]]
        assert np.array_equal(v>0, w>0)
        accepted = 0
    elif kind == "switch":
        edges = (len(w)*i+j).astype(np.int32)
        draws = rng.integers(len(i), size=(10*len(i),2),dtype=np.int32)
        accepted = LIB.switches(len(w), v, edges, len(draws), draws)
        assert np.array_equal(np.count_nonzero(v,axis=0), np.count_nonzero(w,axis=0))
    else:
        raise ValueError(kind)
    a,b = np.nonzero(v)
    assert np.array_equal(i,a)
    assert np.array_equal(np.bincount(i*256+w[i,j]), np.bincount(a*256+v[a,b]))
    return v, accepted


def metrics(w):
    paths = search(w)
    base = int(min(p.graph[0] for p in paths))
    row = dict(base=base)
    for price in (1,2):
        p,k = select(paths, price)
        row.update({f"{field}_{price}":int(val) for field,val in dict(
            transposed=p.transposed, graph=p.graph[k], math=p.math[k],
            saved=base-p.graph[k]-p.math[k], terms=k,
            edges=2*p.entries[:k,4].sum()).items()})
    return row


def run(folder, dest, draws):
    dest.mkdir(exist_ok=True, parents=True)
    summary = {}
    for ix, name in enumerate(("worm","fly")):
        _, w = load(folder, name)
        true = metrics(w)
        summary[name] = {"observed":true}
        print(name, true, flush=True)
        for k, kind in enumerate(("counts","switch")):
            start = time.monotonic()
            scores = []
            with (dest/f"{name}_{kind}.csv").open("w", newline="") as f:
                out = csv.DictWriter(f, fieldnames=["draw","accepted",*true],lineterminator="\n")
                out.writeheader()
                for h in range(draws):
                    seed = [270101, ix, k, h]
                    v, accepted = shuffled(w, kind, seed)
                    record = metrics(v)
                    if h==0:
                        again, steps = shuffled(w, kind, seed)
                        assert accepted==steps and np.array_equal(v,again)
                        assert record == metrics(again)
                    out.writerow(dict(draw=h,accepted=accepted,**record))
                    f.flush()
                    scores.append(record["saved_1"])
            p = (1+sum(s>=true["saved_1"] for s in scores))/(1+draws)
            result = dict(draws=draws, mean=float(np.mean(scores)), low=min(scores),
                          high=max(scores), upper_p=p, bonferroni=min(1.,4*p))
            summary[name][kind] = result
            print(name,kind,result,"seconds",round(time.monotonic()-start,2),flush=True)
    (dest/"controls.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("dest",type=Path)
    ap.add_argument("--draws",type=int,default=99)
    args = ap.parse_args()
    run(args.folder,args.dest,args.draws)
