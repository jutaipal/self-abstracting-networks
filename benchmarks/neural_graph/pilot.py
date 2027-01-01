"""Locked evaluation. Run as a module with output directory and kernel path."""
import hashlib
import json
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import sklearn
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from san.hasa import DenseReLU, write_archive, read_archive, write_sums, read_sums
from san.hasa.neural_graph import SHIFT
from .train import dataset, fit, SEEDS
from .kernel import prepare


def save(path,d):
    path.write_text(json.dumps(d,sort_keys=True,indent=1,allow_nan=False)+"\n")


def rate(y,z):
    logp = log_softmax(z.astype(float),axis=1)
    p = np.exp(logp)
    guess = p.argmax(1)
    confidence = p.max(1)
    error = guess != y
    bad = error & (confidence >= .9)
    losses = -logp[np.arange(len(y)),y]
    recalls = [float((guess[y==i]==i).mean()) for i in range(10)]
    ece = 0.
    for i in range(10):
        mask = np.minimum(9,(10*confidence).astype(int))==i
        ece += abs((confidence[mask]-(~error[mask])).sum())/len(y)
    return dict(accuracy=float(1-error.mean()), nll=float(losses.mean()), recall=recalls,
                worst_recall=min(recalls), confident_errors=int(bad.sum()),
                confident_rate=float(bad.mean()), ece=float(ece),
                confident_nll=float(losses[bad].mean()) if bad.any() else None,
                q99_nll=float(np.quantile(losses,.99)),
                error_auroc=float(roc_auc_score(error,1-confidence)) if len(np.unique(error))==2 else None)


def check(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or a.tobytes()!=b.tobytes():
        raise ArithmeticError("prediction or parameter drift")


def description(g):
    return dict(bytes=len(g.code()), adds=sum(l.additions for l in g.layers),
                definitions=sum(len(l.pairs) for l in g.layers),
                depth=max(l.depth for l in g.layers),
                layers=[l.bill() for l in g.layers])


def time_call(fn):
    fn()
    values=[]
    for _ in range(7):
        start = perf_counter_ns()
        for _ in range(9):
            fn()
        values.append((perf_counter_ns()-start)/9)
    return values


def mine(net,seed,key,folder,timing):
    graphs, table = {}, {}
    for name,nested,prices,limit in (
            ("unshared",False,(1.,),0), ("flat",False,(1.,)*5,144),
            ("neutral",True,(1.,)*5,144), ("shift",True,SHIFT,144)):
        start = perf_counter_ns()
        g,trace = write_sums(net,prices=prices,nested=nested,max_definitions=limit)
        timing[name+"_search_ns"] = perf_counter_ns()-start
        payload = g.code()
        graphs[name] = g = read_sums(payload)
        restored = g.restore()
        for a,b in zip(net.weights+net.biases,restored.weights+restored.biases):
            check(a,b)
        if payload!=g.code():
            raise ArithmeticError("noncanonical signed graph")
        table[name] = dict(**description(g),trace=trace)
    g = graphs["shift"]
    table["same_as_neutral"] = g.code()==graphs["neutral"].code()
    if write_sums(g.restore(),prices=SHIFT)[0].code()!=g.code():
        raise ArithmeticError("rewrite drift")
    (folder/(key+".sgn")).write_bytes(g.code())
    # Shuffle each output's input assignments, preserving its exact weight counts.
    rng = np.random.default_rng(seed+190000)
    shuffled = tuple(np.stack([rng.permutation(col) for col in w.T],axis=1) for w in net.weights)
    control = DenseReLU(shuffled,net.biases,net.divisor)
    table["shuffled"] = description(write_sums(control,prices=SHIFT)[0])
    return graphs,table


def run(folder,so):
    folder.mkdir(exist_ok=True,parents=True)
    (train,val,locked),manifest = dataset()
    save(folder/"splits.json",manifest)
    # All fitting, checkpoint selection and price choices finish before evaluation.
    xt,yt = train
    linear = LogisticRegression(max_iter=1500).fit(xt/16,yt)
    results = {}
    times = {}
    models = {}
    for seed,perm in [(s,False) for s in SEEDS]+[(SEEDS[0],True)]:
        for ternary in (False,True):
            key = ("null_" if perm else "")+("int" if ternary else "float")+str(seed)
            timing = times[key] = {}
            t = perf_counter_ns()
            net,history = fit(train,val,seed,ternary,perm)
            timing["training_ns"] = perf_counter_ns()-t
            t = perf_counter_ns()
            blob,ar = write_archive(net)
            timing["packing_ns"] = perf_counter_ns()-t
            restored = read_archive(blob)
            if write_archive(restored)[0]!=blob:
                raise ArithmeticError("archive drift")
            (folder/(key+".snr")).write_bytes(blob)
            row = results[key] = dict(seed=seed, permuted=perm, ternary=ternary,
                                      archive=ar, size=len(blob), history=history,
                                      selected_epoch=min(history,key=lambda e:e[1])[0],
                                      sha256=hashlib.sha256(blob).hexdigest())
            graphs = {}
            if ternary:
                graphs,row["sums"] = mine(net,seed,key,folder,timing)
            models[key] = net,restored,graphs
            print("frozen",key,len(blob),flush=True)
    x,y = locked
    shift = np.zeros_like(x).reshape(-1,8,8)
    shift[:,:,1:] = x.reshape(-1,8,8)[:,:,:-1]
    tests = dict(test=x,right=shift.reshape(-1,64))
    results["linear"] = {}
    raw = {"y":y}
    for split,inputs in tests.items():
        z = linear.decision_function(inputs/16)
        raw["linear_"+split] = z
        results["linear"][split] = rate(y,z)
    for key,(net,restored,graphs) in models.items():
        row = results[key]
        for split,inputs in tests.items():
            z = net.logits(inputs)
            raw[key+"_"+split] = z
            check(z,restored.logits(inputs))
            row[split] = rate(y,z)
            row[split]["max_abs_logit_delta"] = 0.
            row[split]["class_disagreements"] = 0
            for name,g in graphs.items():
                check(z,g.logits(inputs))
                fn = prepare(so,g,inputs)
                check(z,fn())
                if split == "test":
                    times[key][name+"_kernel_ns"] = time_call(fn)
            if split == "test":
                times[key]["reference_ns"] = time_call(lambda: net.logits(inputs))
        print(key,round(row["test"]["accuracy"],4),round(row["right"]["accuracy"],4),flush=True)
    save(folder/"results.json",results)
    np.savez_compressed(folder/"logits.npz",**raw)
    save(folder/"runtime.json",dict(timing=times,linux_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                    python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,
                                    platform=platform.platform()))


if __name__ == "__main__":
    run(Path(sys.argv[1]),sys.argv[2])
