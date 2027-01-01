"""Conditional randomization over all eight recipients as one paired panel."""
from pathlib import Path
import sys
import numpy as np

from benchmarks.float_primitives.pilot import sha,store
from san.hasa import learn_vocabulary,encode_ordered,decode_ordered
from san.hasa.float_primitives import _nll
from san.hasa.neuron_alignment import response_signatures
from .study import Panel, TARGETS, SEEDS, decide, correlations,blocks


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    panel = Panel()
    hold = {k:response_signatures(panel.net[k],panel.hold) for k in TARGETS}
    draws = []
    plans = []
    # Freeze all selection before any assessment of locked labels.
    for seed in (None,*SEEDS):
        trial = dict(seed=seed)
        draws.append(trial)
        randomized = learn_vocabulary(panel.shuffled(seed)) if seed else panel.book
        for arm in (("weight_null","probe_null") if seed else ("aligned",)):
            q = {}
            trial[arm] = q
            for k in TARGETS:
                m = panel.net[k]
                p = panel.permuted(k,seed) if arm=="probe_null" else panel.maps[k]
                fit = p.apply(m)
                v = randomized if arm=="weight_null" else panel.book
                g,order,info = decide(m,fit,p,v,panel.val,.005,shortcut=True)
                b = encode_ordered(g,order)
                if len(b)!=info["selected"]["bytes"]:
                    raise ArithmeticError("charged size mismatch")
                row = q[k] = dict(**info["selected"],sha=sha(b),fast=info["fast"],
                                  map_hex=p.code().hex(),
                                  hold_corr=correlations(panel.refhold,hold[k],p))
                plans.append((row,k,b))
        if seed is None or seed%5==0:
            print("frozen",seed,flush=True)
    store(out/"null_plans.json.gz",draws)
    x,y = blocks()[0]["test"]
    left = np.zeros_like(x).reshape(-1,8,8)
    left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    both = np.vstack((x,left.reshape(-1,64)))
    original = {k:[panel.net[k].logits(batch) for batch in np.split(both,2)] for k in TARGETS}
    for row,k,b in plans:
        g,_ = decode_ordered(b)
        for label,z,r in zip(("ordinary","left"),np.split(g.logits(both),2),original[k]):
            delta = int((z.argmax(1)==y).sum()-(r.argmax(1)==y).sum())
            change = int(np.sum(z.argmax(1)!=r.argmax(1)))
            loss = _nll(z,y)-_nll(r,y)
            row[label] = dict(delta_correct=delta,changed=change,delta_nll=loss,
                              passed=delta>=0 and loss<=.001)
    observed = np.mean([q["bytes"] for q in draws[0]["aligned"].values()])
    summary = {}
    for arm in ("weight_null","probe_null"):
        means = np.array([np.mean([q["bytes"] for q in d[arm].values()]) for d in draws[1:]])
        p = float((1+(means<=observed).sum())/(len(means)+1))
        summary[arm] = dict(observed=float(observed),mean=float(means.mean()),min=float(means.min()),
            max=float(means.max()),ties=int(np.sum(means==observed)),p=p,adjusted=min(1.,2*p))
    store(out/"controls.json.gz",dict(summary=summary,rows=draws))
    print(summary)


if __name__=="__main__":
    run(Path(sys.argv[1]))
