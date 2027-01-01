"""Exploratory response to failed confirmation. Fresh, larger primitive directions."""
from itertools import product
from math import gcd
from pathlib import Path
import json
import numpy as np

from induce import Grammar, fixtures

OUT=Path(__file__).resolve().parent


def solve_single(gr,X,y):
    # Exhaust every possible single clause. Screen in bounded batches.
    Phi=gr.values(X)
    survivors=[]
    for start in range(0,len(gr.w),512):
        stop=min(start+512,len(gr.w))
        hits=(Phi@gr.w[start:stop].T>=0)==y[:,None]
        survivors.extend((start+np.flatnonzero(hits.all(axis=0))).tolist())
    if not survivors:
        return None
    best=min(survivors,key=lambda i:(gr.bits[i],i))
    return dict(ids=[best],clause=gr.describe(best),bits=2+gr.bits[best],
                surviving_clauses=len(survivors))


def main():
    X,ys,blocks,perm=fixtures()
    tr,confirm,_=blocks
    fit=tr|confirm
    # This test shell is separate from the original train, confirmation and test.
    U=np.array([(x,y,r) for x,y,r in product(range(-16,17),range(-16,17),range(17))
              if max(abs(x),abs(y),r)>11 and gcd(x,y,r)==1],dtype=np.int32)
    report=[]
    also=Grammar(2)
    previous=json.loads((OUT/"laws.json").read_text())["results"]["2"]["models"]
    for target,(m,y) in enumerate(zip(previous,ys)):
        if m is not None and m["confirm"]["errors"]==0:
            continue
        row=dict(target=target,quadratic_refit=also.learn(X[fit],y[fit]),expansions=[])
        for d in (3,4):
            gr=Grammar(d)
            sol=solve_single(gr,X[fit],y[fit])
            row["expansions"].append(dict(degree=d,candidates=len(gr.w),fit=sol))
            if sol is not None:
                break
        report.append(row)
    # Independent evaluator, after synthesis is complete.
    x,y,r=U.T
    truth=x**4+y**4<=r**4
    for row in report:
        if row["target"]!=3:
            continue
        def assess(gr,model):
            if model is None:
                return None
            chosen=gr.w[list(model["ids"])]
            prediction=(gr.values(U[:,perm])@chosen.T>=0).all(axis=1)
            return int(np.sum(prediction!=truth))
        row["original_fresh_errors"]=assess(also,previous[3])
        row["quadratic_refit_fresh_errors"]=assess(also,row["quadratic_refit"])
        for entry in row["expansions"]:
            entry["fresh_errors"]=assess(Grammar(entry["degree"]),entry["fit"])
    result=dict(fresh_n=len(U),reopened=report)
    (OUT/"expansion.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
