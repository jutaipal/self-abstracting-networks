"""Post hoc control for stopping time. Observe checkpoints without changing the trainer."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from benchmarks.neural_graph import train
from .prepare import exchange, PANELS, store, sha, models
from .study import candidate, compare, rounded


def run(out):
    data,_ = exchange()
    fits = models(out,"exchanged")
    summary = {}
    for k in PANELS["exchanged"]:
        row = summary[k] = {}
        stop = None
        for tag in ("true","permuted"):
            # Record exactly the unmodified 70 freeze calls during optimization.
            epochs = []
            original = train.DenseReLU
            def record(*args,**kwargs):
                m = original(*args,**kwargs)
                epochs.append(m)
                return m
            with patch.object(train,"DenseReLU",record):
                best,h = train.fit(data["target_train"],data["target_validation"],k,permute=tag=="permuted")
            if len(epochs)!=70:
                raise AssertionError("trainer lifecycle changed")
            if tag=="true":
                stop = int(np.argmin([v[1] for v in h]))
                compare(best,fits[k])
                compare(epochs[stop],best)
            choice = row[tag] = dict(history=h)
            for name,t in (("paired",stop),("last",69)):
                net = epochs[t]
                q = rounded(net,11)
                b,codec = candidate(net,11,q)
                _,local = candidate(net,11,q,local=True)
                choice[name] = dict(epoch=t+1,sha=sha(b),online=codec["bytes"],local=local["bytes"],
                                    saving=local["bytes"]-codec["bytes"])
    store(out/"matched.json.gz",summary)
    for tag in ("true","permuted"):
        for name in ("paired","last"):
            savings = [r[tag][name]["saving"] for r in summary.values()]
            print(tag,name,savings,float(np.mean(savings)),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
