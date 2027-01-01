"""Open the key and holdout probes only after all predictions are written."""
from collections import Counter
from itertools import combinations, permutations
import csv
from math import isqrt
import json
from pathlib import Path

import numpy as np
from san.hasa.urhasa.replay import predict_triples, probes
from blind import read


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def cut(parent):
    if parent.count(-1)!=1:
        return None
    top = parent.index(-1)
    for _ in parent:
        children = [j for j,p in enumerate(parent) if p==top]
        if len(children)>=2:
            return (top,children)
        if not children:
            return None
        top = children[0]
    raise AssertionError("cycle")


def neighborhood(g,h,radius):
    # Known nested/disjoint prior. A subtree's intersection neighborhood
    # is contained in its ancestors'. Break unary ties by observed gain.
    adj = [{j for j in range(7) if j==i or h[i,j]>8*radius} for i in range(7)]
    order = [(len(adj[i]),g[i],i) for i in range(7)]
    result = []
    for i in range(7):
        above = [j for j in range(7) if adj[i]<=adj[j] and order[i]<order[j]]
        result.append(min(above,key=lambda j:order[j]) if above else -1)
    return result


def moments(row,n):
    y = dict(zip(probes(7),np.array(row)/n,strict=True))
    g = np.array([2*(y[()]-y[i,]) for i in range(7)])
    h = np.array([[g[i]+g[j]-2*(y[()]-y[tuple(sorted((i,j)))]) for j in range(7)]
                  for i in range(7)])
    return g,h


def main():
    key = records("key.jsonl")
    test = np.array(read("unseen.csv"))/2**25
    corners = [i for i,w in enumerate(key) if w["arms"]]
    assert len(corners)==96 and len(key)==128
    result = {}
    permutation = np.array(list(permutations(range(7))))
    wrong_label_hits = np.zeros(len(permutation),dtype=int)
    null_seed = np.random.default_rng(38100)
    shuffled = np.zeros(9999,dtype=int)
    frows, predictions = [], []
    for exp in (12,16,20,22,25):
        raw = read(f"n{exp}.csv")
        items = records(f"fit{exp}.jsonl")
        n = 2**exp
        radius = (isqrt(8*n-1)+1)/n
        scores = Counter(correct_cut=0,wrong_cut=0,abstain=0,correct_tree=0,
                         baseline_tree=0,baseline_cut=0,negative_calls=0)
        extras = Counter()
        negative = Counter()
        errors = []
        for k,(entry,w,row) in enumerate(zip(items,key,raw,strict=True)):
            fit = entry["fit"]
            valid = fit["status"]=="ok"
            if not w["arms"]:
                negative[w["kind"]+" / "+fit["status"]] += 1
                scores["negative_calls"] += valid
                continue
            g,h = moments(row,n)
            baseline = neighborhood(g,h,radius)
            ref = (w["root"],w["arms"])
            assert ref == cut(w["parent"])
            scores["baseline_tree"] += baseline==w["parent"]
            scores["baseline_cut"] += cut(baseline)==ref
            frows.append([k,exp,w["seed"],w["kind"],fit["status"],baseline])
            if not valid:
                scores["abstain"] += 1
                continue
            scores["correct_tree"] += fit["parent"]==w["parent"]
            scores["correct_cut" if (fit["root"],fit["arms"])==ref else "wrong_cut"] += 1
            wanted = "positive" if w["private"] else "zero"
            extras[wanted+" / "+fit["extra"]] += 1
            q = np.array(fit["q"])
            wmass = np.array(fit["w"])
            actual_q = np.array(w["q"])/100
            actual_w = np.array([s.count("1")/16 for s in w["masks"]])
            scores["q_covered"] += int(np.sum((q[:,0]<=actual_q)&(actual_q<=q[:,1])))
            scores["mass_covered"] += int(np.sum((wmass[:,0]<=actual_w)&(actual_w<=wmass[:,1])))
            if exp==25:
                # Whole anonymous-control relabellings preserve joint outcomes.
                root_match = permutation[:,fit["root"]]==ref[0]
                inputs_match = (np.sort(permutation[:,fit["arms"]],axis=1)==ref[1]).all(axis=1)
                matches = root_match & inputs_match
                wrong_label_hits += matches
                shuffled += matches[null_seed.integers(len(matches),size=len(shuffled))]
                rates = predict_triples(fit)
                for j,(a,b,c) in enumerate(combinations(range(7),3)):
                    trunc = .5*(1-g[a]-g[b]-g[c]+h[a,b]+h[b,c]+h[a,c])
                    trunc = min(.5,max(0.,trunc))
                    absent = .5*(1-max(g[a],g[b],g[c]))
                    predicted = rates[a,b,c]
                    errors.append(np.abs(np.array([predicted,trunc,absent])-test[k,j]))
                    predictions.append([k,a,b,c,test[k,j],predicted,trunc,absent])
        result[exp] = dict(scores=dict(scores),residual=dict(extras),negative=dict(negative))
        if exp==25:
            result[exp]["predictions"] = dict(n=len(errors),
                mae_tree_drop3_maxgain=np.mean(errors,axis=0).tolist(),
                max_tree_drop3_maxgain=np.max(errors,axis=0).tolist())
            result[exp]["ablation"] = {a:dict(Counter(items[i][a] for i in corners))
                                        for a in ("perfect","floor0","sticky")}
            result[exp]["permutation"] = dict(mean_exact=float(wrong_label_hits.mean()),
                max_random=int(max(shuffled)),replicates=len(shuffled),
                p_plus_one=float((1+sum(shuffled>=scores["correct_cut"]))/(len(shuffled)+1)))
    for name,header,rows in [("predictions","id a b c test tree drop3 maxgain",predictions),
                              ("outcomes","id exp seed fan status baseline",frows)]:
        with open(name+".csv","w",newline="") as fp:
            out = csv.writer(fp,lineterminator="\n")
            out.writerow(header.split())
            out.writerows(rows)
    Path("results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for k,v in result.items():
        print(k,v["scores"])
    print(result[25])


if __name__=="__main__":
    main()
