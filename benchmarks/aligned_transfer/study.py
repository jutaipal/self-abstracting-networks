"""Functional matching and a matched repetition of the persistent writer."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter_ns
import gzip
import io
import json
import sys
import zipfile

import numpy as np

from san.hasa import (HiddenOrder,align_neurons,decode_ordered,encode_ordered,
                      FrozenExpressions,TreeNetwork,TransferSession,fixed_grid,
                      learn_vocabulary,literal_pairs,relative_error,transfer_sweep)
from san.hasa.float_primitives import _nll
from san.hasa.neuron_alignment import match_signatures,response_signatures
from san.hasa.primitive_transfer import PENALTY_GRID
from benchmarks.float_primitives.pilot import sha,store
from benchmarks.neural_graph.pilot import rate
from benchmarks.primitive_transfer.fit import DONORS,TARGETS,network,blocks,shuffle
from benchmarks.primitive_transfer.pilot import SCHEDULES,check,raw_error

ROOT = Path(__file__).resolve().parents[1]/"primitive_transfer"/"results"
SEEDS = tuple(range(87101,87140))
LIMITS = (.005,.0025)
ARMS = ("aligned","original","weight_null","probe_null","grid","fresh","flat",
        "strict","high","cycle","reverse","low")


def correlations(a,b,p):
    return [float(np.mean(np.sum(t[0]*u[0][:,order],axis=0)))
            for t,u,order in zip(a,b,p.orders)]


def disrupted(sig,seed):
    ix = np.random.default_rng(seed).permutation(len(sig[0][0]))
    return tuple((a[ix],b[ix]) for a,b in sig)


class Panel:
    def __init__(self):
        data,manifest = blocks()
        if manifest!=json.loads((ROOT/"splits.json").read_text()):
            raise ValueError("split mismatch")
        records = json.loads(gzip.decompress((ROOT/"training.json.gz").read_bytes()))
        self.val = data["target_validation"]
        self.fit = data["donor_train"][0][:384]
        self.hold = data["donor_train"][0][384:]
        self.net,self.sig,self.maps,self.aligned = {},{},{},{}
        self.audit = {}
        for k in (*DONORS,*TARGETS):
            if sha((ROOT/(str(k)+".snr")).read_bytes())!=records[str(k)]["sha"]:
                raise ValueError("unexpected checkpoint")
            m = self.net[k] = network(ROOT,k)
            self.sig[k] = response_signatures(m,self.fit)
            if k==DONORS[0]:
                self.reference = m
                self.ref = self.sig[k]
                self.identity = HiddenOrder(tuple(np.arange(len(b)) for b in m.biases[:-1]))
                self.refhold = response_signatures(m,self.hold)
                self.half = [response_signatures(m,x) for x in np.array_split(self.fit,2)]
            p = self.identity if k==DONORS[0] else match_signatures(self.ref,self.sig[k])
            self.maps[k] = p
            a = self.aligned[k] = p.apply(m)
            r = HiddenOrder.decode(p.code(),p.widths).inverse().apply(a)
            for l,u in zip(m.weights+m.biases,r.weights+r.biases):
                if l.tobytes()!=u.tobytes():
                    raise ArithmeticError("hidden relabelling drift")
            sig = response_signatures(m,self.hold)
            split = [match_signatures(ref,response_signatures(m,x))
                     for ref,x in zip(self.half,np.array_split(self.fit,2))]
            rng = np.random.default_rng(94000+k)
            planted = HiddenOrder(tuple(rng.permutation(w) for w in p.widths))
            back,matched = align_neurons(m,planted.apply(m),self.fit)
            known = [int(np.sum(np.array(x)==y)) for x,y in
                     zip(matched.orders,planted.inverse().orders)]
            equivalent = np.array_equal(back.logits(self.hold),m.logits(self.hold))
            self.audit[k] = dict(order=p.orders,order_hex=p.code().hex(),bits=p.bits,
                fit_corr=correlations(self.ref,self.sig[k],p),
                hold_corr=correlations(self.refhold,sig,p),
                original_corr=correlations(self.refhold,sig,self.identity),
                active=[int((u*u).sum(axis=0).astype(bool).sum()) for u,v in sig],
                half_stability=[float(np.mean(np.array(c)==d)) for c,d in zip(*[m.orders for m in split])],
                recovered=known,exact_restoration=equivalent)
            for x in (self.hold,self.val[0]):
                y,z = m.logits(x),a.logits(x)
                if np.max(abs(y-z))>1.e-4 or np.any(y.argmax(1)!=z.argmax(1)):
                    raise ArithmeticError("functional reordering changed class or score")
        self.donors = [self.aligned[k] for k in DONORS]
        self.book = learn_vocabulary(self.donors)

    def permuted(self,k,seed):
        return match_signatures(self.ref,disrupted(self.sig[k],seed*100+k%100))

    def shuffled(self,seed):
        return [shuffle(m,seed*100+k%100) for k,m in zip(DONORS,self.donors)]


def order_cost(p):
    return 1+(len(p.code()) if p else 0)


def decide(original,ordered,p,book,val,e,*,prices=(1.,),grammar=None,depth=4,shortcut=False):
    """Check validation against the original network, including arithmetic drift."""
    x,y = val
    z = original.logits(x)
    nll = _nll(z,y)
    overhead = order_cost(p)
    base = literal_pairs(original)
    limit = 1+base.bill()["bytes"]
    trace = []

    def feasible(g,row):
        v = g.logits(x)
        change = int(np.sum(z.argmax(1)!=v.argmax(1)))
        delta = _nll(v,y)-nll
        row.update(changed=change,delta=delta)
        return not change and delta<=.001

    # Only for the null replicates. At a fixed depth, every additional merge
    # removes four bytes and adds at most two. The unique fully merged tree is
    # shortest if it beats every fully merged shallower prefix and is feasible.
    if shortcut:
        first = next(transfer_sweep(ordered,book,prices=prices,penalties=(0.,),depth=depth))
        sizes = [len(g.code())+overhead for g in first]
        full = first[-1]
        if (grammar is not None or min(prices)*32<10 or
                not sizes[-1]<min([limit]+sizes[:-1])):
            raise ValueError("shortcut preconditions")
        row = dict(index=depth-1,bytes=sizes[-1],error=relative_error(ordered,full))
        if row["error"]<=e and feasible(full,row):
            return full,p,dict(selected=row,fast=True)

    paths = transfer_sweep(ordered,book,prices=prices,grammar=grammar,depth=depth)
    plans = [g for path in paths for g in path]
    for i,g in enumerate(plans):
        trace.append(dict(index=i,bytes=len(g.code())+overhead,error=relative_error(ordered,g)))
    for row in sorted(trace,key=lambda a:(a["bytes"],a["error"],a["index"])):
        if row["bytes"]>=limit or row["error"]>e:
            continue
        g = plans[row["index"]]
        if feasible(g,row):
            return g,p,dict(selected=row,trace=trace,fast=False)
    return base,None,dict(selected=dict(index=-1,bytes=limit,error=0.),trace=trace,fast=False)


def verify(m,g,p,info):
    blob = encode_ordered(g,p)
    r,q = decode_ordered(blob)
    if q!=p or encode_ordered(r,q)!=blob or len(blob)!=info["selected"]["bytes"]:
        raise ArithmeticError("wire length or order mismatch")
    dense = r.expand()
    restored = q.inverse().apply(dense) if q else dense
    if any(x.tobytes()!=y.tobytes() for x,y in zip(m.biases,restored.biases)):
        raise ArithmeticError("bias drift")
    if abs(raw_error(m,restored)-info["selected"]["error"])>1.e-10:
        raise ArithmeticError("error not invariant")
    if isinstance(r,TreeNetwork):
        _,bill = r.prepare()
    else:
        bill = r.bill()
    info.update(program=bill,map_bytes=order_cost(p)-1,sha=sha(blob))
    return r,blob


def save_timings(path,timings):
    """Keep the preparation label and numeric seeds sortable in the JSON writer."""
    store(path,{str(k):v for k,v in timings.items()})


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    start = perf_counter_ns()
    panel = Panel()
    vtime = {"prepare":perf_counter_ns()-start}
    original = [panel.net[k] for k in DONORS]
    junk = panel.shuffled(SEEDS[0])
    grammars = {key:FrozenExpressions(donors,book) for key,donors,book in (
        ("aligned",panel.donors,panel.book),("original",original,learn_vocabulary(original)),
        ("weight_null",junk,learn_vocabulary(junk)))}
    saved = json.loads(gzip.decompress((ROOT/"decisions.json.gz").read_bytes()))["models"]
    records,plans,blobs = {},{},{}
    for k in TARGETS:
        m = panel.net[k]
        record = records[k] = {}
        times = vtime[k] = {}
        chosen = plans[k] = {}
        blobs[k] = {}
        for arm in ARMS:
            t = perf_counter_ns()
            group = grammars.get(arm,grammars["aligned"])
            p = panel.maps[k]
            ordered = panel.aligned[k]
            if arm=="original":
                p,ordered = None,m
            if arm=="probe_null":
                p = panel.permuted(k,SEEDS[0])
                ordered = p.apply(m)
            book = (fixed_grid() if arm=="grid" else learn_vocabulary([ordered])
                    if arm=="fresh" else group.vocab)
            for e in LIMITS:
                name = arm+"_"+str(e)
                g,q,info = decide(m,ordered,p,book,panel.val,e,prices=SCHEDULES.get(arm,(1.,)),
                                   grammar=group if arm=="strict" else None,
                                   depth=1 if arm=="flat" else 4)
                chosen[name],payload = verify(m,g,q,info)
                if e==.005 and arm in ("aligned","weight_null","probe_null","cycle","strict"):
                    blobs[k][arm+".bin"] = payload
                if arm=="original":
                    old = saved[str(k)]["transfer"][str(e)]["selected"]
                    if old["sha"]!=sha(g.code()):
                        raise ArithmeticError("original baseline changed")
                if arm not in ("grid","fresh") and isinstance(g,TreeNetwork):
                    info["witnessed"] = group.matches(g)
                record[name] = info
            times[arm] = perf_counter_ns()-t
        print("frozen",k,[record[n+"_0.005"]["selected"]["bytes"] for n in ARMS[:5]],flush=True)
    store(out/"maps.json",panel.audit)
    store(out/"plans.json.gz",dict(decisions=records,penalties=PENALTY_GRID,arms=ARMS,
          schedules=SCHEDULES,books={k:dict(sizes=g.vocab.sizes,sha=sha(g.vocab.code()),
                                            slopes=g.vocab.slopes.tolist()) for k,g in grammars.items()}))
    save_timings(out/"time_ns.json",vtime)
    # The first read of locked predictions is after all candidate choices.
    x,y = blocks()[0]["test"]
    left = np.zeros_like(x).reshape(-1,8,8)
    left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    scores = {}
    for k in TARGETS:
        row = scores[k] = {}
        outputs = dict(labels=y)
        for split,inputs in (("ordinary",x),("left",left.reshape(-1,64))):
            z = panel.net[k].logits(inputs)
            ref = rate(y,z)
            results = row[split] = dict(source=ref)
            outputs[split+"_source"] = z
            a = panel.aligned[k].logits(inputs)
            results["reorder"] = dict(changes=int(np.sum(a.argmax(1)!=z.argmax(1))),
                                      max_delta=float(abs(a-z).max()))
            for name,g in plans[k].items():
                results[name],v = check(g,inputs,y,z,ref)
                if name in ("aligned_0.005","original_0.005","weight_null_0.005","probe_null_0.005"):
                    outputs[split+"_"+name] = v
        buf = io.BytesIO()
        np.savez_compressed(buf,**outputs)
        with zipfile.ZipFile(out/(str(k)+".zip"),"w") as f:
            for name,b in blobs[k].items():
                f.writestr(zipfile.ZipInfo(name),b)
            f.writestr(zipfile.ZipInfo("scores.npz"),buf.getvalue())
    store(out/"scores.json.gz",scores)


if __name__=="__main__":
    run(Path(sys.argv[1]))
