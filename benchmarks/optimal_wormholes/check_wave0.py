"""Independent bounded numerical oracle for whole blocks. The Cartesian
product over coordinates factors because the unary costs add and errors
are pointwise. Every legal nested construction history is still visited."""
from pathlib import Path
import json
import sys
import numpy as np
from check_nested import trees
from check_deep import fields
from check_entry import save
from check_stopping import load


def oracle(data,e,cap):
    n,w = data.shape
    residual = data-data[:,:1]
    plan,pool = trees(n,True)
    cache = {}
    def cost(g):
        if g not in cache:
            rs = residual[list(g)]
            # Include every possible integer value up to the largest observation.
            candidates = np.arange(int(rs.max())+1)[:,None,None]
            mask = (np.abs(candidates-rs)<=e).all(axis=1)
            cache[g] = int(w+mask.argmax(axis=0).sum()) if mask.any(axis=0).all() else None
        return cache[g]
    terms = set()
    for built,kept,literals,groups,(tags,refs),(tokens,copies) in pool:
        costs = [cost(g) for g in groups]
        if None in costs:
            continue
        store = tags+kept+sum(costs[k] for k in refs)
        if store<=cap:
            bits = 1+8*n+8*(w-1)*literals+store+tokens+sum(costs[k] for k in copies)
            terms.add((bits,n+built+kept,store,built,kept))
    body = cost(tuple(range(n)))
    shared = None if body is None or body+3>cap else (1+8*n+3*n+3+body,n+2,3+body,1,1)
    if shared is not None:
        assert shared in terms
    return plan,terms,shared


def main(out):
    evidence = list(load(out/"manifest.tsv"))
    ids = {r["source"]:r["sha256"] for r in evidence}
    assert len(ids)==len(evidence)==len(set(ids.values()))
    held = {r["source"] for r in evidence if r["split"]=="test"}
    records = list(load(out/"calibration.tsv"))
    assert set(r["source"] for r in records)==held
    assert len(records)==5*len(held)
    controls = {r["view"] for r in records}
    assert controls=={"raw","anchor","wrong_anchor","permuted","sc"}
    logs = json.loads((out/"calibration.json").read_text())
    selected = {str(r["seed"]):r["selected"] for r in logs}
    print("Input identities",len(ids),"held out",len(held))
    for view in sorted(controls):
        rs = [r for r in records if r["view"]==view]
        assert len(rs)==len(held)
        print(view,"RMSE",round(float(np.sqrt(np.mean([float(x["mse"]) for x in rs]))),6),
              "max error",round(max(float(x["max_error"]) for x in rs),5),
              "exact blocks after rounding",sum(x["exact_rounded"] for x in rs))
    data = {}
    for line in (out/"blocks.tsv").read_text().splitlines():
        name,err,*rows = line.split("\t")
        assert name not in data and len(rows)==3 and int(err)==1
        data[name] = np.array([[int(x) for x in r.split(",")] for r in rows],dtype=int)
        assert data[name].shape==(3,256)
    expected = {k+"_"+s for k in held for s in ("anchor",selected[k.split("-")[0]])}
    decisions = list(load(out/"decisions.tsv"))
    assert {r["case"] for r in decisions} == set(data) == expected
    assert len(decisions)==len(expected)
    answers=[]
    for r in decisions:
        label=r["case"]
        values=data[label]
        source,view=label.split("_")
        plan,terms,shared=oracle(values,r["e"],r["cap"])
        old=fields(r["previous"])
        ans=fields(r["result"])
        score=lambda t: 2*t[0]+t[1]
        for m in (old,ans):
            assert m[:5] in terms and m[5]+m[1]<=r["B"] and m[-1]==score(m)+m[5]
            assert m[5]==3+m[6]+m[7]+2*m[8] and m[6]==7
        # This fixed trial has ample room for all histories.
        exhaustive=min(score(t)+plan for t in terms if plan+t[1]<=r["B"])
        good=shared is not None and score(shared)+9<score(old)
        assert (r["buy"]=="true")==good
        if good:
            assert ans[:5]==shared and ans[5]==19 and ans[-1]<old[-1]
        else:
            assert old==ans
        answers.append(dict(source=source,view=view,previous=old[-1]/2,reuse=ans[-1]/2,
                            buy=int(good),exhaustive=exhaustive/2,
                            model_gap=(score(ans)+plan-exhaustive)/2))
    save(out/"block_scores.tsv",answers)
    for v in sorted({r["view"] for r in answers}):
        rs=[r for r in answers if r["view"]==v]
        n=len(rs)
        print(v,n,"block decisions on",n*3*256,"values",sum(r["buy"] for r in rs),"buys")
        for parity,kind in enumerate(("shared","unrelated")):
            part=[r for r in rs if int(r["source"].split("-")[1])%2==parity]
            print(kind,"buys",sum(r["buy"] for r in part),"of",len(part))
        for k in ("previous","reuse","exhaustive","model_gap"):
            print(k,round(float(np.mean([r[k] for r in rs])),6))
    print("All wave outputs verified against exhaustive histories and per-coordinate integer boxes.")


if __name__=="__main__":
    main(Path(sys.argv[1]))
