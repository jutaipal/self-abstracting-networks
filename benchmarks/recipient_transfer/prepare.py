"""Freeze targets without running the compression experiment or scoring test predictions."""
from pathlib import Path
import json
import sys
import zipfile

import numpy as np
from scipy.spatial.distance import cdist

from san.hasa import write_archive, read_archive
from benchmarks.neural_graph.train import fit
from benchmarks.residual_transfer.prepare import (blocks, read, get_models, sha, store,
                                                  DONORS, TARGETS, select)

PREVIOUS = Path(__file__).resolve().parents[1]/"residual_transfer"/"results"
PANELS = dict(original=tuple(TARGETS), repeat=tuple(k+1000 for k in TARGETS),
              exchanged=tuple(range(77201,77209)), random_labels=tuple(range(78201,78205)))


def exchange():
    data,meta = blocks()
    new = data.copy()
    indices = meta["indices"].copy()
    train,valid,test = ("target_train","target_validation","test")
    ix = len(data[test][1])
    new[test] = tuple(a[:ix] for a in data[train])
    combined = tuple(np.concatenate((u[ix:],v)) for u,v in zip(data[train],data[test]))
    keep = cdist(combined[0],np.vstack((new[valid][0],new[test][0]))).min(1)>10
    new[train] = tuple(a[keep] for a in combined)
    indices[test] = meta["indices"][train][:ix]
    indices[train] = np.asarray(meta["indices"][train][ix:]+meta["indices"][test])[keep].tolist()
    distances = {}
    for i,(key,(x,_)) in enumerate(new.items()):
        for other in list(new)[:i]:
            value = float(cdist(x,new[other][0]).min())
            if value<=10 or set(indices[key])&set(indices[other]):
                raise ArithmeticError("overlap in exchanged split")
            distances[key+"__"+other] = value
    return new,dict(indices=indices,min_distance=distances)


def models(out,panel):
    if panel in ("original","repeat"):
        source = get_models(PREVIOUS,0 if panel=="original" else 1000)
        return {k:source[k] for k in PANELS[panel]}
    targets = read(out/"targets.json.gz")
    result = {}
    with zipfile.ZipFile(out/(panel+".zip")) as z:
        for k in PANELS[panel]:
            b = z.read(str(k)+".snr")
            if sha(b)!=targets[str(k)]["sha"]:
                raise ArithmeticError("checkpoint changed")
            result[k] = read_archive(b)
    return result


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    earlier = read(PREVIOUS/"targets.json.gz")
    ordinary,manifest = blocks()
    new,swapped = exchange()
    store(out/"splits.json.gz",dict(ordinary=manifest,exchanged=swapped))
    targets = {}
    for panel,keys in PANELS.items():
        prefit = panel in ("original","repeat")
        data = ordinary if prefit else new
        if prefit:
            nets = models(out,panel)
        else:
            nets = {}
            with zipfile.ZipFile(out/(panel+".zip"),"w") as archive:
                for k in keys:
                    model,history = fit(data["target_train"],data["target_validation"],k,
                                        permute=panel=="random_labels")
                    b,_ = write_archive(model)
                    archive.writestr(zipfile.ZipInfo(f"{k}.snr"),b)
                    targets[k] = dict(history=history,sha=sha(b),archive_bytes=len(b))
                    nets[k] = read_archive(b)
        for k,m in nets.items():
            if prefit:
                targets[k] = dict(sha=earlier[str(k)]["sha"],
                                  archive_bytes=earlier[str(k)]["archive_bytes"])
            for tag,p in (("primary",11),("coarse",9),("fine",14)):
                trace = select(m,data["target_validation"],p)
                if prefit and tag!="fine" and trace!=earlier[str(k)][tag]:
                    raise ArithmeticError("prior target mismatch")
                targets[k][tag] = trace
        print(panel,[(k,targets[k]["primary"][-1]["precision"]) for k in keys],flush=True)
    store(out/"targets.json.gz",targets)


if __name__=="__main__":
    run(Path(sys.argv[1]))
