"""Phase sensitivity and deployment checks on already measured networks."""
import gzip
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from san.hasa import (guarded_classes,make_class_guard,pair_sweep,read_archive,
                      read_pairs)
from benchmarks.neural_graph.pilot import time_call
from benchmarks.neural_graph.train import dataset
from .pilot import sha,store,SCHEDULES


def phases(model,e):
    schedules = model["schedules"]
    key = {.5:"low",1.:"equal",2.:"high"}
    out = {}
    for name in ("cycle","reverse"):
        prices = SCHEDULES[name]
        for shift in range(5):
            options = [(model["raw"]["bytes"],0.,-1,"dense")]
            for i in range(len(schedules["equal"]["trace"])):
                source = key[prices[(i+shift)%5]]
                t = schedules[source]["trace"][i]
                if t["accepted"] and t["error"]<=e:
                    options.append((t["bytes"],t["error"],i,source))
                if not shift and t!=schedules[name]["trace"][i]:
                    raise ArithmeticError("reprice trace changed with order")
            best = min(options)
            if not shift and best[0]!=schedules[name]["chosen"][str(e)]["bytes"]:
                raise ArithmeticError("choice changed")
            out[name+str(shift)] = best
    return out


def audit(net,g,guard,x):
    classes,z,radius = guarded_classes(g,guard,x)
    if z.tobytes()!=g.logits(x).tobytes():
        raise ArithmeticError("guard changed graph scores")
    z0 = net.logits(x)
    err = np.linalg.norm(z0.astype(float)-z,axis=1)
    if (err>radius).any():
        raise ArithmeticError("score bound violated")
    safe = classes>=0
    wrong = z0.argmax(1)!=z.argmax(1)
    if (wrong & safe).any():
        raise ArithmeticError("incorrect acceptance")
    return dict(accepted=int(safe.sum()),referrals=int((~safe).sum()),
                changed=int(wrong.sum()),incorrect_accepted=int(np.sum(wrong & safe)),
                max_error_ratio=float(np.max(err/radius)),median_radius=float(np.median(radius)),
                deferred=np.flatnonzero(~safe).tolist())


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    models = json.loads(gzip.decompress((root/"frozen.json.gz").read_bytes()))["models"]
    x,_ = dataset()[0][2]
    left = np.zeros_like(x).reshape(-1,8,8)
    left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    results,timing = {},{}
    for key,model in models.items():
        if model["permuted"]:
            continue
        with zipfile.ZipFile(root/(key+".zip")) as f:
            blob = f.read("source.snr")
        if sha(blob)!=model["source"]:
            raise ArithmeticError("wrong source")
        net = read_archive(blob)
        row = results[key] = dict(phases={str(e):phases(model,e) for e in (.001,.005,.01,.02)})
        timing[key] = dict(dense=time_call(lambda: net.logits(x)))
        for name in ("equal","high"):
            gs = pair_sweep(net,prices=SCHEDULES[name])
            for e in (.005,.01,.02):
                pick = model["schedules"][name]["chosen"][str(e)]
                if pick["visit"]<0:
                    raise ArithmeticError("expected a compact graph")
                g = read_pairs(gs[pick["visit"]].code(True))
                if sha(g.code())!=pick["sha256"]:
                    raise ArithmeticError("plan drift")
                guard = make_class_guard(net,g)
                row[name+"_"+str(e)] = dict(test=audit(net,g,guard,x),
                    left=audit(net,g,guard,left.reshape(-1,64)),overhead=len(guard))
                if name=="high" and e==.005:
                    timing[key].update(graph=time_call(lambda:g.logits(x)),
                        guarded=time_call(lambda:guarded_classes(g,guard,x)))
                    with zipfile.ZipFile(out/(key+"_guard.zip"),"w") as f:
                        f.writestr(zipfile.ZipInfo("model.fpg"),g.code(True))
                        f.writestr(zipfile.ZipInfo("bounds.bin"),guard)
        print(key,row["high_0.005"]["test"]["accepted"],flush=True)
    store(out/"audit.json.gz",results)
    store(out/"inference_ns.json",timing)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
