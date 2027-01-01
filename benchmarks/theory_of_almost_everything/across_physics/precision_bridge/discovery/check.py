"""Rescore saved results independently of both the learner and the simulator."""
from collections import defaultdict, Counter
from pathlib import Path
import csv
import gzip
import json
import numpy as np

OUT = Path("out")
E = 1e-9


def rows(name):
    op = gzip.open if name.endswith('.gz') else open
    with op(OUT/name,"rt") as f:
        yield from csv.DictReader(f,delimiter="\t")


def f(family,x):
    if family=="phase":
        return (1-np.cos(x))/2
    assert family=="square"
    return x**2


def factor(operation, z, ids):
    vals = z[:,ids]
    if operation=="identity":
        assert len(ids)==1
        return vals[:,0]
    assert len(ids)==2 and operation in ("minimum","product")
    a,b = vals.T
    return (a+b-abs(a-b))/2 if operation=="minimum" else a*b


def response(key, x, z, family, ids):
    op, gate = key
    b = factor(op,z,ids)
    return f(family,x*b) if gate=="before" else b*f(family,x)


def audit():
    assert __debug__
    panels = {r["id"]:r for r in rows("panels.tsv")}
    designs = {r["id"]:r for r in json.loads((OUT/"designs.json").read_text())}
    assert len(panels)==32 and designs.keys()==panels.keys()
    seen = defaultdict(set)
    for r in rows("endpoints.tsv.gz"):
        p = panels[r["id"]]
        x = float(r["x"])
        seen[r["id"],r["block"]].add(x)
        ids = list(map(int,p["true"].split(",")))
        assert abs(float(r["y"])-f(p["family"],x)*all(r["bits"][i]=="1" for i in ids))<1e-13
    tests = defaultdict(list)
    for r in rows("test.tsv.gz"):
        tests[r["id"],r["function"],r["gate"]].append(r)
    design_keys = {}
    for token,p in panels.items():
        u,v = seen[token,"discovery"],seen[token,"confirm"]
        assert not u.intersection(v) and (len(u),len(v))==(96,36)
        a = designs[token]
        trial = a["design"]
        if trial is None:
            continue
        box = np.array(a["bounds"])
        pts = np.random.default_rng(int(p["seed"])+10000).uniform(*box.T,size=(4096,9))
        ids = list(map(int,p["true"].split(",")))
        # Recompute each gate's equation by analytic identities. Use the node
        # ID only here in this two-family audit, never to generate proposals.
        assert all(item["control"]["columns"]==ids and not item["control"]["inverted"]
                   for item in a["codes"])
        keys = [(r["control"]["operation"],"before" if r["node"]==0 else "after")
                for r in a["codes"]]
        design_keys[token]=keys
        expected = np.column_stack([response(key,pts[:,0],pts[:,1:],p["family"],ids) for key in keys])
        sep = np.min(np.diff(np.sort(expected,axis=1),axis=1),axis=1)
        i = np.argmax(sep)
        assert np.array_equal(trial["settings"],pts[i])
        assert np.max(abs(expected[i]-trial["predictions"]))<1e-13
        assert sep[i]>2*trial["radius"]
        assert abs(float(p["max_margin"])-(sep[i]-2*trial["radius"]))<1e-12
    print("Verified 32 disjoint splits and all maximin choices from the analytic laws.")
    n,first,pooled,success,worst = 0,0,0,0,0.
    for r in rows("worlds.tsv"):
        token = r["id"]
        key = r["function"],r["gate"]
        d = tests.pop((token,*key))
        p = panels[token]
        assert len(d)==256
        x = np.array([float(t["x"]) for t in d])
        z = np.array([[float(t[f"z{i}"]) for i in range(8)] for t in d])
        assert not set(x).intersection(seen[token,"discovery"]|seen[token,"confirm"])
        ref = response(key,x,z,p["family"],list(map(int,p["true"].split(","))))
        assert max(abs(ref-[float(t["target"]) for t in d]))<1e-13
        proposed = designs[token]["design"]
        if proposed is not None:
            j = design_keys[token].index(key)
            truth = proposed["predictions"][j]
            assert abs(float(r["reading"])-truth)<=proposed["radius"]
            assert int(r["chosen"])==j
        if r["chosen"]:
            err = max(abs(ref-[float(t["pred"]) for t in d]))
            assert abs(err-float(r["test_max"]))<1e-13
            worst = max(worst,err)
            success += int(err<=E)
        naive = max(abs(ref-[float(t["pooled"]) for t in d]))
        assert abs(naive-float(r["pooled_max"]))<1e-12
        n += len(d)
        first += bool(r["first_max"]) and float(r["first_max"])<=E
        pooled += int(naive<=E)
    assert n==24576 and not tests
    print(f"{n} predictions, {success}/96 successful one-query fits, first rival {first}/96, pooled {pooled}/96.")
    print(f"Max absolute error vs independent evaluation {worst:.6g}.")
    for k in ("1","2"):
        a = [r for r in panels.values() if r["controls"]==k]
        print(k,"control(s):",sum(int(r["recovered"]) for r in a),"/",len(a),
              "recovered, random robust fraction",np.mean([float(r["random_robust"]) for r in a]))
    print("Masked",dict(Counter(p["masked"] for p in panels.values())))
    print("Survivors in 608 shuffled panels",dict(Counter(r["survivors"] for r in rows("null.tsv"))))


if __name__=="__main__":
    audit()
