"""Frozen transfer benchmark. No label access in vocabulary learning."""
import gzip
import io
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import zipfile

import numpy as np

from benchmarks.float_primitives.pilot import sha,store
from benchmarks.neural_graph.pilot import rate
from san.hasa import (DenseReLU, FrozenExpressions, TransferSession, TreeNetwork,
                      fixed_grid, learn_vocabulary, literal_pairs, pair_sweep,
                      read_tree, read_pairs, relative_error, select_pairs,
                      select_tree, transfer_sweep)
from san.hasa.primitive_transfer import PENALTY_GRID,TRANSFER_PRICES
from .fit import DONORS,TARGETS,blocks,dictionaries,network,shuffle


LIMITS = (.005,.0025)
SCHEDULES = dict(transfer=(1.,),low=(.5,),high=(2.,),cycle=TRANSFER_PRICES,
                 reverse=(1.,2.,.5,1.))
POLICIES = (*SCHEDULES,"fresh","shuffled","base_only","grid","archive","strict","flat")


def raw_error(net,m):
    return float(np.sqrt(sum(np.square(w.astype(float)-v).sum()
                    for w,v in zip(net.weights,m.weights)) /
                    sum(np.square(w.astype(float)).sum() for w in net.weights)))


def details(net,g,grammar=None):
    blob = g.code()
    tree = isinstance(g,TreeNetwork)
    r = read_tree(blob) if tree else read_pairs(blob)
    if r.code()!=blob:
        raise ArithmeticError("program not stable")
    bill = r.prepare()[1] if tree else r.bill()
    if tree and grammar:
        bill["witnessed"] = grammar.matches(r)
    return dict(**bill,sha=sha(blob),depth=len(r.vocab.sizes) if tree else 0,
                error=relative_error(net,r),fallback=not tree and bill["definitions"]==0)


def path_diagnostics(net,book,grammar):
    # One compulsory four-cycle pass, separate from deployment selection.
    session = TransferSession(net,book)
    steps = [session.advance() for _ in range(4)]
    info = [details(net,g,grammar) for g in steps]
    for prev in steps[:-1][::-1]:
        if prev.code()!=session.undo().code():
            raise ArithmeticError("backtracking drift")
    if session.undo() is not net:
        raise ArithmeticError("source drift")
    return info


def plan(root,net,val,books,grammars):
    start = perf_counter_ns()
    fresh = learn_vocabulary([net])
    times = dict(fresh_fit=perf_counter_ns()-start)
    libraries = dict(books,fresh=fresh,base_only=books["transfer"].base_only(),grid=fixed_grid())
    records = dict(paths={k:path_diagnostics(net,books[k],g) for k,g in grammars.items()},
                   dense=literal_pairs(net).bill())
    half = DenseReLU(tuple(w.astype(np.float16).astype(np.float32) for w in net.weights),
                     net.biases,net.divisor)
    chosen = dict(source=net,half=half)
    records["half"] = dict(bytes=records["dense"]["bytes"]-sum(w.size*2 for w in net.weights),
                           error=raw_error(net,half))
    for method in (*POLICIES,"previous"):
        tick = perf_counter_ns()
        if method=="previous":
            proposals = pair_sweep(net,prices=(2.,))
            reference = None
        else:
            lib = method if method in libraries else "transfer"
            reference = grammars.get(lib)
            paths = transfer_sweep(net,libraries[lib],prices=SCHEDULES.get(method,(1.,)),
                      depth=1 if method=="flat" else 4,
                      grammar=grammars["transfer"] if method=="strict" else None)
            proposals = [g for history in paths for g in history]
        row = records[method] = {}
        for limit in LIMITS:
            solver = select_pairs if method=="previous" else select_tree
            g,trace = solver(net,proposals,*val,e=limit)
            tag = method+"_"+str(limit)
            row[str(limit)] = dict(selected=details(net,g,reference),trace=trace)
            if row[str(limit)]["selected"]["error"]>limit:
                raise ArithmeticError("coefficient error")
            chosen[tag] = read_tree(g.code()) if isinstance(g,TreeNetwork) else read_pairs(g.code())
        times[method] = perf_counter_ns()-tick
    return records,chosen,times


def check(m,x,y,z,orig):
    v = m.logits(x)
    if not np.isfinite(v).all():
        raise ArithmeticError("nonfinite prediction")
    row = rate(y,v)
    if hasattr(m,"expand"):
        delta = float(np.max(np.abs(m.expand().logits(x)-v)))
        if delta>1.e-4:
            raise ArithmeticError("independent expansion drift")
        row["expansion_delta"] = delta
    row["changed"] = np.flatnonzero(v.argmax(1)!=z.argmax(1)).tolist()
    row["delta_nll"] = row["nll"]-orig["nll"]
    row["delta_correct"] = int(np.sum(v.argmax(1)==y)-np.sum(z.argmax(1)==y))
    row["passed"] = row["delta_correct"]>=0 and row["delta_nll"]<=.001
    row["max_logit_difference"] = float(abs(v-z).max())
    return row,v


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    data,manifest = blocks()
    if manifest!=json.loads((root/"splits.json").read_text()):
        raise ArithmeticError("changed split")
    models = json.loads(gzip.decompress((root/"training.json.gz").read_bytes()))
    for seed in (*DONORS,*TARGETS):
        if sha((root/(str(seed)+".snr")).read_bytes())!=models[str(seed)]["sha"]:
            raise ArithmeticError("changed model")
    books = dictionaries(root)
    donors = [network(root,seed) for seed in DONORS]
    grammars = dict(transfer=FrozenExpressions(donors,books["transfer"]),
                    shuffled=FrozenExpressions([shuffle(m,s+90000) for m,s in zip(donors,DONORS)],
                                               books["shuffled"]))
    table,selected,timing = {},{},{}
    for seed in TARGETS:
        k = str(seed)
        net = network(root,seed)
        r,plans,t = plan(root,net,data["target_validation"],books,grammars)
        table[k],selected[k],timing[k] = r,plans,t
        print("frozen",seed,[(method,r[method]["0.005"]["selected"]["bytes"])
                 for method in ("transfer","cycle","grid","fresh","strict")],flush=True)
    store(out/"decisions.json.gz",dict(models=table,penalties=PENALTY_GRID,prices=SCHEDULES,
            donor_unique={k:[len(v) for v in g.tables] for k,g in grammars.items()}))
    store(out/"timing_ns.json",timing)
    # Test access starts after all networks and all arms have been frozen.
    x,y = data["test"]
    shift = np.zeros_like(x).reshape(-1,8,8)
    shift[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    scores = {}
    for key,plans in selected.items():
        scores[key] = {}
        raw = dict(y=y)
        for split,inputs in (("ordinary",x),("left",shift.reshape(-1,64))):
            z = plans["source"].logits(inputs)
            orig = rate(y,z)
            sub = scores[key][split] = {}
            for name,m in plans.items():
                sub[name],v = check(m,inputs,y,z,orig)
                if name in ("source","transfer_0.005","cycle_0.005","grid_0.005"):
                    raw[split+"_"+name] = v
        buf = io.BytesIO()
        np.savez_compressed(buf,**raw)
        with zipfile.ZipFile(out/(key+".zip"),"w") as f:
            f.writestr(zipfile.ZipInfo("scores.npz"),buf.getvalue())
            for name in ("transfer","cycle","grid","strict","fresh"):
                f.writestr(zipfile.ZipInfo(name+".bin"),plans[name+"_0.005"].code())
    store(out/"metrics.json.gz",scores)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
