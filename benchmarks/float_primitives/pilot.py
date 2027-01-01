"""Price interventions and locked prediction checks for the float32 compiler."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
from time import perf_counter_ns

import numpy as np

from san.hasa import (DenseReLU, literal_pairs, pair_sweep, select_pairs, read_pairs,
                      relative_error, write_archive, read_archive)
from san.hasa.float_primitives import CYCLE, PENALTIES
from benchmarks.neural_graph.pilot import rate
from benchmarks.neural_graph.train import dataset, fit

BASE = Path(__file__).resolve().parents[1]/"neural_graph"/"results"
SCHEDULES = dict(equal=(1.,), low=(.5,), high=(2.,), cycle=CYCLE,
                 reverse=(1.,2.,1.,.5,1.), unit=(1.,))
EPS = (0.,.001,.005,.01,.02)
SEEDS = list(range(74101,74105))+list(range(74201,74205))
PRIMARY = .01


def sha(x):
    return hashlib.sha256(x).hexdigest()


def store(path, data):
    buf = (json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()
    path.write_bytes(gzip.compress(buf,compresslevel=9,mtime=0) if path.suffix==".gz" else buf)


def choose(raw,gs,trace,e):
    fits = [(r["bytes"],r["error"],i) for i,r in enumerate(trace)
            if r["accepted"] and r["error"]<=e and e>0]
    i = min([(raw.bill()["bytes"],0.,-1)]+fits)[2]
    return (raw if i<0 else gs[i]),i


def variants(net,val,seed):
    raw = literal_pairs(net)
    x,y = val
    plans,log,cost = {},{},{}
    for name,prices in SCHEDULES.items():
        t = perf_counter_ns()
        gs = pair_sweep(net,prices=prices,unit_only=(name=="unit"))
        cost[name] = perf_counter_ns()-t
        _,trace = select_pairs(net,gs,x,y,e=max(EPS))
        choices = {}
        for e in EPS:
            g,i = choose(raw,gs,trace,e)
            b = g.code()
            c = g.code(True)
            decoded = read_pairs(c)
            if decoded.code()!=b or read_pairs(b).code()!=b or len(b)!=g.bill()["bytes"]:
                raise ArithmeticError("encoding drift")
            if relative_error(net,decoded)>e:
                raise ArithmeticError("error budget violated")
            if g.logits(x).tobytes()!=decoded.logits(x).tobytes():
                raise ArithmeticError("validation replay mismatch")
            tag = name+"_"+str(e)
            plans[tag] = decoded
            choices[str(e)] = dict(**g.bill(),visit=i,error=relative_error(net,g),
                                   sha256=sha(b),packed=len(c))
        log[name] = dict(prices=prices,trace=trace,chosen=choices)
    # Separate reversibility check, with lambda held fixed.
    replay = pair_sweep(net,prices=CYCLE,penalties=[1000.]*len(CYCLE))
    codes = [sha(g.code()) for g in replay]
    if codes[0]!=codes[2] or codes[0]!=codes[4]:
        raise ArithmeticError("path dependence at fixed lambda")
    # Same four-byte parameters per column but independent permutations.
    rng = np.random.default_rng(seed+500000)
    w = tuple(np.stack([rng.permutation(v) for v in m.T],axis=1) for m in net.weights)
    shuffled = DenseReLU(w,net.biases,net.divisor)
    comparisons = {}
    for label,source in (("trained",net),("shuffled",shuffled)):
        proposals = pair_sweep(source)
        rows = [dict(**g.bill(),error=relative_error(source,g)) for g in proposals]
        comparisons[label] = dict(curve=rows, size=min(
            [literal_pairs(source).bill()["bytes"]]+[r["bytes"] for r in rows if r["error"]<=PRIMARY]))
    return plans,dict(schedules=log,fixed_penalty=codes,control=comparisons),cost


def baselines(net):
    # Keep all float32 biases. Compare against storage-only rounding and
    # best rank truncation satisfying e per layer. Use dense if cheaper.
    weights = tuple(w.astype(np.float16).astype(np.float32) for w in net.weights)
    approx = DenseReLU(weights,net.biases,net.divisor)
    svd = []
    for w in net.weights:
        u,s,v = np.linalg.svd(w.astype(float),full_matrices=False)
        r = int(np.searchsorted(np.cumsum(s*s),(1.-PRIMARY**2)*np.dot(s,s)))+1
        svd.append(dict(rank_at_e=r,full_rank=len(s),parameters=w.size,
                        factor_parameters=r*sum(w.shape)))
    half_bytes = literal_pairs(net).bill()["bytes"]-sum(2*w.size for w in net.weights)
    archive,report = write_archive(net)
    if any(d["factor_parameters"]<d["parameters"] for d in svd):
        raise ArithmeticError("need to evaluate a competitive low-rank candidate")
    return archive,approx,dict(half_bytes=half_bytes,
                  half_error=relative_error(net,literal_pairs(approx)),svd=svd,
                  lossless_bytes=len(archive),lossless_method=report["method"])


def measure(g,x,y,z,reference):
    est = g.logits(x)
    if not np.isfinite(est).all():
        raise ArithmeticError("nonfinite score")
    delta = est.astype(float)-z
    rank = np.sort(z,axis=1)
    margin = rank[:,-1]-rank[:,-2]
    changes = np.flatnonzero(est.argmax(1)!=z.argmax(1))
    safe = margin.astype(float)>2*abs(delta).max(1)
    if np.any(safe[changes]):
        raise ArithmeticError("margin check failed")
    score = rate(y,est)
    if hasattr(g,"expand"):
        err = float(np.max(abs(g.expand().logits(x)-est)))
        if err>1.e-4:
            raise ArithmeticError("direct and expanded graph disagree")
        score["expansion_max_abs"] = err
    score.update(changes=changes.tolist(),margin_safe=int(safe.sum()),
                 delta_nll=score["nll"]-reference["nll"],
                 delta_correct=int(np.sum(est.argmax(1)==y)-np.sum(z.argmax(1)==y)),
                 max_delta=float(abs(delta).max()),rmse=float(np.sqrt(np.mean(delta**2))))
    score["pass"]=score["delta_correct"]>=0 and score["delta_nll"]<=.001
    return score,est


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    (train,val,locked),manifest = dataset()
    if manifest!=json.loads((BASE/"splits.json").read_text()):
        raise ArithmeticError("split drift")
    store(out/"splits.json",manifest)
    frozen,records,timing = {},{},{}
    for seed,control in [(s,False) for s in SEEDS]+[(74101,True)]:
        key = ("null_" if control else "")+str(seed)
        history = []
        if seed>=74201:
            net,history = fit(train,val,seed)
        else:
            with zipfile.ZipFile(BASE/(key+".zip")) as f:
                net = read_archive(f.read(("null_" if control else "")+"float"+str(seed)+".snr"))
        archive,half,base = baselines(net)
        plans,info,timing[key] = variants(net,val,seed)
        raw = literal_pairs(net)
        records[key] = dict(seed=seed,permuted=control,history=history,
                            source=sha(archive),baselines=base,
                            raw=dict(**raw.bill(),packed=len(raw.code(True))),**info)
        frozen[key] = net,half,archive,plans
        print("frozen",key,[(k,records[key]["schedules"][k]["chosen"]["0.01"]["bytes"])
                              for k in SCHEDULES],flush=True)
    store(out/"frozen.json.gz",dict(penalties=PENALTIES,eps=EPS,models=records))
    store(out/"search_ns.json",timing)
    # No locked evaluation until every deployment decision has been recorded.
    x,y = locked
    left = np.zeros_like(x).reshape(-1,8,8)
    left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    scores = {}
    for key,(net,half,archive,plans) in frozen.items():
        outputs = {"labels":y}
        scores[key] = {}
        for split,inputs in (("test",x),("left",left.reshape(-1,64))):
            z = net.logits(inputs)
            orig = rate(y,z)
            outputs[split+"_source"] = z
            row = scores[key][split] = dict(source=orig)
            for name,g in dict(half=half,**plans).items():
                row[name],est = measure(g,inputs,y,z,orig)
                if name.endswith("_0.01") or name=="half":
                    outputs[split+"_"+name] = est
            print(key,split,[(n,len(row[n+"_0.01"]["changes"]),
                  row[n+"_0.01"]["delta_correct"],round(row[n+"_0.01"]["delta_nll"],5))
                    for n in SCHEDULES],flush=True)
        # Primary programs are fully specified by the traces, source and script.
        # Preserve all predictions and the source for independent replay.
        buf = io.BytesIO()
        np.savez_compressed(buf,**outputs)
        with zipfile.ZipFile(out/(key+".zip"),"w") as f:
            f.writestr(zipfile.ZipInfo("source.snr"),archive)
            f.writestr(zipfile.ZipInfo("logits.npz"),buf.getvalue())
            f.writestr(zipfile.ZipInfo("equal.fpg"),plans["equal_0.01"].code(True))
            f.writestr(zipfile.ZipInfo("cycle.fpg"),plans["cycle_0.01"].code(True))
    store(out/"scores.json.gz",scores)


if __name__=="__main__":
    run(Path(sys.argv[1]))
