"""Independent numerical checks. No imports from the solver or data generator."""
from functools import lru_cache
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import numpy as np

OUT = Path("out")
OLD = Path("../out")


def rows(name):
    op = gzip.open if name.suffix==".gz" else open
    with op(name,"rt") as f:
        yield from csv.DictReader(f,delimiter="\t")


def check(a,b):
    assert np.max(np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float)))<2e-12


def control(z,ids,op):
    a = z[:,ids[0]+1]
    if op=="identity":
        assert len(ids)==1
        return a
    b = z[:,ids[1]+1]
    if op=="minimum":
        return (a+b-abs(a-b))/2
    assert op=="product"
    return a*b


def law(family,loc,x,t):
    def f(a):
        return .5-.5*np.cos(a) if family=="phase" else a*a
    return f(t*x) if loc=="before" else f(x)*t


@lru_cache(None)
def panel(token):
    number,fam,n = token.split("_")
    seed = int(number)
    roles = np.random.default_rng(seed).permutation(8)
    ids = sorted(roles[:int(n)])
    pairs = [(o,l) for o in (["identity"] if n=="1" else ["product","minimum"])
             for l in ["before","after"]]
    top = np.array([7.4 if fam=="phase" else 1.6]+[1.]*8)
    z = np.random.default_rng(seed+10000).uniform(0,top,(4096,9))
    pred = np.stack([law(fam,l,z[:,0],control(z,ids,o)) for o,l in pairs],axis=1)
    pt = z[np.diff(np.sort(pred),axis=1).min(axis=1).argmax()]
    if seed<74400:
        check(pt,archive[token]["design"]["settings"])
        assert [(a["control"]["operation"],"before" if a["node"]==0 else "after")
                for a in archive[token]["codes"]]==pairs
    return fam,ids,pairs,top,pt,roles


def expected(r,z):
    fam,ids,_,_,pt,_ = panel(r["panel"])
    t = control(z,ids,r["op"])
    kind = r["kind"]
    if kind in ("curved","nested"):
        for _ in range(2 if kind=="nested" else 1):
            t = t-int(r["k"])*t*(1-t)/8
    elif kind=="adversarial":
        t = t+.5*t*(1-t)*(t-control(pt[None],ids,r["op"])[0])
    elif kind=="unseen":
        t = (np.exp(1.7*t)-1)/(np.exp(1.7)-1)
    else:
        assert kind=="plain"
    return law(fam,r["location"],z[:,0],t)


def fitted(r,z,solution):
    fam,ids,pairs,_,_,_ = panel(r["panel"])
    i,op,k,n = solution.split("/")
    group,loc = pairs[int(i)]
    t = control(z,ids,group)
    for _ in range(int(n)):
        if op=="id":
            assert int(k)==0
            break
        if op=="square":
            h = -t*(1-t)
        elif op=="cube":
            h = -t*(1-t)*(t+1)
        elif op=="fold":
            h = -np.minimum(t,1-t)/2
        else:
            assert op=="wave"
            h = np.sin(2*np.pi*t)/(2*np.pi)
        t = t+int(k)*h/8
    return law(fam,loc,z[:,0],t)


def audit(name,log,expected_count):
    events = defaultdict(list)
    for t in rows(OUT/log):
        events[t["id"]].append(t)
    runs = list(rows(OUT/name))
    assert len(runs)==expected_count and len({r["id"] for r in runs})==len(runs)
    nconfirmed,nevents,nextra = 0,0,0
    for r in runs:
        fam,ids,pairs,top,pt,roles = panel(r["panel"])
        seed = int(r["seed"])
        assert seed==int(r["panel"][:5])*100+pairs.index((r["op"],r["location"]))
        check(expected(r,pt[None]),float(r["initial"]))
        old = [i for i in range(len(pairs)) if
               abs(fitted(r,pt[None],f"{i}/id/0/1")[0]-float(r["initial"]))<=.025000001]
        if "original" in r:
            assert old==([int(r["original"])] if r["original"] else [])
        if "prior20" in r:
            assert bool(int(r["prior20"]))==(r["kind"]=="curved" and bool(old))
        history = events.pop(r["id"],[])
        assert len(history)==int(r["tests"])
        nevents += len(history)
        if history:
            z = np.array([json.loads(t["settings"]) for t in history])
            assert np.all((0<=z)&(z<=top)) and len(np.unique(np.vstack([pt,z]),axis=0))==len(z)+1
            observed = z.copy()
            if r.get("policy")=="rewired":
                observed[:,1+roles[:4]] = z[:,1+roles[[2,3,0,1]]]
            target = expected(r,observed)
            y = np.array([float(t["reading"]) for t in history])
            e = np.array([float(t["radius"]) for t in history])
            if "signal" in history[0]:
                check(target,[t["signal"] for t in history])
            if r.get("policy")=="noise":
                assert np.all(abs(target-y)<=e+2e-12)
            else:
                check(y,target)
            if old and "prior" in history[0]:
                prior = fitted(r,z,f"{old[0]}/id/0/1")
                check(prior,[t["prior"] for t in history])
                fail = np.flatnonzero(abs(prior-y)>e)
                if "first_rejection" in r:
                    assert int(r["first_rejection"])==(fail[0]+1 if len(fail) else 0)
                else:
                    assert int(r["rejected"])==int(bool(len(fail)))
        test = np.random.default_rng(seed+2000000).uniform(0,top,size=(256,9))
        assert pt[0] not in test[:,0] and (not history or not np.intersect1d(test[:,0],z[:,0]).size)
        if not r["solution"]:
            assert r["max_error"]==""
            continue
        assert history[-1]["status"]=="confirmed"
        nconfirmed += 1
        sol = r["solution"]
        assert np.all(abs(fitted(r,z,sol)-y)<=e+2e-12)
        assert abs(fitted(r,pt[None],sol)[0]-float(r["initial"]))<=.025000001+2e-12
        err = np.max(abs(expected(r,test)-fitted(r,test,sol)))
        check(err,r["max_error"])
        if "resolved" in r:
            assert int(r["resolved"])==int(err<=1e-9)
            assert int(r["false_accept"])==int(err>1e-9)
        else:
            assert int(r["was_wrong"])==int(err>1e-9)
            for key,prefix,decision in (("proposal","","designed_reject"),("random","random_","random_reject")):
                u = np.array([json.loads(r[key])])
                assert u[0,0] not in test[:,0]
                v = fitted(r,u,sol)[0]
                w = expected(r,u)[0]
                check(v,r[prefix+"prediction"])
                check(w,r[prefix+"reading"])
                assert int(r[decision])==int(abs(v-w)>float(r["radius"]))
                nextra += 1
    assert not events
    print(name,len(runs),"runs,",nevents,"follow-ups,",nconfirmed,"confirmed predictions rescored,",
          nextra,"additional probes.")


if __name__=="__main__":
    assert __debug__
    archive = {a["id"]:a for a in json.loads((OLD/"designs.json").read_text())}
    audit("scores.tsv","trials.tsv.gz",2016)
    audit("adaptive.tsv","adaptive_trials.tsv.gz",690)
    audit("counterexample.tsv","counterexample_trials.tsv.gz",672)
    print("Recomputed observations and held-out maxima agree to within 2e-12.")
