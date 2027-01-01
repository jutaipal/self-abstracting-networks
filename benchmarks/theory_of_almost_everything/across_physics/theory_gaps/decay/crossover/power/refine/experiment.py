"""Frozen comparison using the original time splits and training regressions."""
import csv
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from benchmark import KINDS, null_panel, performance
from controls import simulate
from iron import catalog, transfers
from transfer import EDGES, panels
from san.hasa.stratified_response import decide_stratified

POWER = Path(__file__).resolve().parents[1]
NOISE = KINDS+("ar97","mixed")
FIELDS = "set seed truth amp kind matched revised time_only strata_only no_serial matched_gain gain time_p strata_p serial_p".split()


def stress(parts,kind,seed):
    if kind in KINDS:
        return null_panel(parts,kind,seed)
    assert kind in ("ar97","mixed")
    rng = np.random.default_rng(seed)
    result = []
    for s,d,x,y in parts:
        noise = np.empty_like(y)
        for k,(a,b) in enumerate(EDGES):
            m = (s==a)&(d==b)
            rho,scale = (.97,1.) if kind=="ar97" else ((.9,.5),(.3,1.),(-.4,2.))[k]
            e = rng.normal(size=int(m.sum()))
            e[1:] *= np.sqrt(1-rho**2)
            noise[m] = scale*lfilter([1.],[1.,-rho],e)
        result.append((s,d,x,.25*x/np.std(parts[0][2])+noise))
    return result


def trial(parts,kind,seed,truth,amp,cohort):
    # Paired controls and alternatives consume the same chronological draws.
    # Independent stress controls keep their original per-edge generator.
    if cohort in ("original","fresh","unseen"):
        assert kind=="gaussian"
        return simulate(parts,truth,amp,seed)
    if truth=="common":
        return stress(parts,kind,seed)
    assert (kind,truth,amp)==("ar85","both",.55)
    return [(s,d,x,y+amp*((-1)**(seed%2)*(1-2*s)+(-1)**((seed//2)%2)*(1-2*d))*x/np.std(parts[0][2]))
            for s,d,x,y in stress(parts,kind,seed)]


def label(detail,style):
    def passes(a):
        if style=="matched" or a["route"]!="stratified":
            return a["matched"]
        if style=="time_only":
            return a["replicated"] and a["time_ok"]
        if style=="strata_only":
            return a["replicated"] and a["stratified_ok"]
        assert style=="no_serial"
        return a["replicated"] and a["time_ok"] and a["stratified_ok"]
    yes = [k for k,a in detail.items() if passes(a)]
    return "both" if len(yes)==2 else yes[0] if yes else "unresolved"


def measure(parts):
    call,diag,fits = decide_stratified(*parts[:3])
    assert call!="unidentified"
    old,relaxed,balanced,both = [label(diag,k) for k in ("matched","time_only","strata_only","no_serial")]
    a = performance(parts[3],fits,old)
    b = a if old==call else performance(parts[3],fits,call)
    # Only one contrast changes its grouping on these three measured schedules.
    changes = [d for d in diag.values() if d["route"]=="stratified"]
    assert len(changes)<=1
    v = changes[0] if changes else {}
    return (old,call,relaxed,balanced,both,a,b,v.get("p_sign",""),v.get("stratified_p",""),v.get("serial_p",""))


def cases(site,i):
    for table in ("original","fresh","nulls"):
        with (POWER/(table+".tsv")).open() as f:
            for r in csv.DictReader(f,delimiter="\t"):
                if r["site"]==site:
                    yield table,int(r["seed"]),r["truth"],float(r["amp"]),r["kind"],r
    for seed in range(141000+i*1000,141064+i*1000):
        yield "unseen",seed,"common",0.,"gaussian",None
        for amp in (.55,.15):
            for truth in ("source","detector","both"):
                yield "unseen",seed,truth,amp,"gaussian",None
    for j,kind in enumerate(NOISE):
        start = 160000+10000*i+1000*j
        for seed in range(start,start+128):
            yield "stress",seed,"common",0.,kind,None
            if kind=="ar85" and seed<start+32:
                yield "persistent",seed,"both",.55,kind,None


def main():
    reg,frames = catalog()
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        parts = panels([frames[k] for k in keys],"concurrent")
        with open(site+".tsv","w") as f:
            writer = csv.writer(f,delimiter="\t",lineterminator="\n")
            writer.writerow(FIELDS)
            n = 0
            for cohort,seed,truth,amp,kind,prev in cases(site,i):
                data = trial(parts,kind,seed,truth,amp,cohort)
                values = measure(data)
                if prev is not None:
                    assert values[0]==prev["new"] and abs(values[5]-float(prev["new_gain"]))<1e-10
                writer.writerow([cohort,seed,truth,amp,kind,*values])
                n += 1
        assert n==1952
        print(site,n,flush=True)


if __name__=="__main__":
    main()
