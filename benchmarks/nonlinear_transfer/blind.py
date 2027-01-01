"""Exploratory control following the label-informed intervention.

No test labels enter retrieval. Do not count training exemplars as free
information in any coding comparison. This assay is excluded from MDL.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

from benchmarks.recipient_transfer.prepare import PANELS,blocks,exchange,store,read
from san.hasa.switch_reader import decode
from .discover import intervention


def halves(model,x):
    x = x.astype(float)/model.divisor
    left = x.reshape(-1,8,8).copy()
    left[:,:,4:] = 0
    left = left.reshape(-1,64)
    (_,h),_ = intervention(model,np.stack([0*x,x-left,left,x]))
    add = h[2]+h[1]-h[0]
    return add,h[3]-add


def predict(model,x,train,neighbors):
    def choose(h):
        high = np.maximum(0,np.maximum(0,h)@model.weights[1]+model.biases[1])
        return (high@model.weights[2]+model.biases[2]).argmax(1)
    add,delta = halves(model,x)
    _,bank = halves(model,train)
    return dict(intact=choose(add+delta),no_interaction=choose(add),
                global_mean=choose(add+bank.mean(0)),one_neighbor=choose(add+bank[neighbors[:,0]]),
                eight_neighbors=choose(add+bank[neighbors].mean(1)))


def run(out):
    rows = {}
    for panel,seeds in PANELS.items():
        data = (blocks() if panel in ("original","repeat") else exchange())[0]
        train = data["target_train"][0]
        x,y = data["test"]
        distances = cdist(x,train)
        if distances.min()<=10:
            raise AssertionError("near duplicate")
        neighbors = np.argsort(distances,axis=1,kind="stable")[:,:8]
        models = decode((out/(panel+".bin")).read_bytes())
        prev = read(out/(panel+".json.gz"))
        for seed,model in zip(seeds,models,strict=True):
            p = predict(model,x,train,neighbors)
            if (p["intact"].tolist()!=prev[str(seed)]["reference"]["prediction"] or
                    p["no_interaction"].tolist()!=prev[str(seed)]["clipped"]["prediction"]):
                raise AssertionError("baseline mismatch")
            rows[seed] = {k:dict(correct=int((v==y).sum()),flips=int((v!=p["intact"]).sum()),
                                 labels=v.tolist()) for k,v in p.items()}
    store(out/"blind.json.gz",rows)
    for keys in ([k for k in rows if k not in PANELS["random_labels"]], PANELS["random_labels"]):
        print({method: [sum(rows[k][method][field] for k in keys) for field in ("correct","flips")]
               for method in rows[keys[0]]})


if __name__=="__main__":
    run(Path(sys.argv[1]))
