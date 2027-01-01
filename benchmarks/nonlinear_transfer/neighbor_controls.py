"""Two baselines for the exploratory nearest-training-image intervention."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
from benchmarks.recipient_transfer.prepare import PANELS,blocks,exchange,store,read
from san.hasa.switch_reader import decode
from .blind import halves


def run(out):
    results = {}
    blind = read(out/"blind.json.gz")
    for panel,keys in PANELS.items():
        data = (blocks() if panel in ("original","repeat") else exchange())[0]
        (train,labels),(x,y) = data["target_train"],data["test"]
        nn = cdist(x,train).argmin(1)
        models = decode((out/(panel+".bin")).read_bytes())
        for k,m in zip(keys,models,strict=True):
            def classify(a):
                h = np.maximum(0,a@m.weights[1]+m.biases[1])
                return (h@m.weights[2]+m.biases[2]).argmax(1)
            a,b = halves(m,x)
            c,d = halves(m,train[nn])
            shift = d-b
            hybrid = classify(np.maximum(0,a+d))
            if hybrid.tolist()!=blind[str(k)]["one_neighbor"]["labels"]:
                raise AssertionError("nearest response mismatch")
            # A simple shrinkage control, same 1-neighbour retrieval and no label.
            whole = a+b
            other = c+d
            scaled = np.linalg.norm(shift,axis=1)/np.maximum(np.linalg.norm(other-whole,axis=1),1e-12)
            pred = dict(neighbor_response=classify(other),half_blend=classify((whole+other)/2),
                        same_scale=classify(whole+np.minimum(1,scaled[:,None])*(other-whole)))
            if panel!="random_labels":
                pred["supervised_1NN"] = labels[nn]
            results[k] = {t:dict(correct=int((v==y).sum()),labels=v.tolist()) for t,v in pred.items()}
    store(out/"neighbor_controls.json.gz",results)
    kept = [v for k,v in results.items() if k not in PANELS["random_labels"]]
    print({key:sum(r[key]["correct"] for r in kept) for key in kept[0]})


if __name__=="__main__":
    run(Path(sys.argv[1]))
