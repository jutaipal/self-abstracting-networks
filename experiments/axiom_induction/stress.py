"""Exploratory third-stage timing and an adversarial support shift."""
from pathlib import Path
import time,json
import numpy as np
from ablate import Full, Arithmetic, fixtures, TASKS, TOL, identical, train

OUT=Path(__file__).resolve().parent


def staged(X,y):
    for label,model in (("arithmetic",Arithmetic()),("shallow",Full(enable_iterative_deepening=False))):
        r=model.fit_empirical(X,y)
        if r.graph.measured_max_err<=TOL*max(1,np.std(y)):
            return r,label
    return Full().fit_empirical(X,y),"full"


def main():
    totals=[]
    rng=np.random.default_rng(10215)
    for seed in [70381,70393,70411,70417]:
        X,T,_=fixtures(seed)
        for name in TASKS:
            y=T[name]
            costs=[[],[]]
            fits={}
            for _ in range(3):
                for i in rng.permutation(2):
                    t=time.perf_counter_ns()
                    model,path=(staged(X[:192],y[:192]) if i else train("full",X[:192],y[:192]))
                    costs[i].append(time.perf_counter_ns()-t)
                    fits[i]=model,path
            p,q=[fits[j][0].graph.eval_batch(X[192:]) for j in range(2)]
            totals.append(dict(seed=seed,task=name,stage=fits[1][1],bit_identical=identical(p,q),
                       changed=int((p!=q).sum()),max_difference=float(max(abs(p-q))),
                       train_ns=costs))
    # Select no model on this case. The same training data support two different truths.
    x=np.tile([-1.,0.,1.],64)
    X=np.column_stack([x,np.zeros(len(x))])
    xt=np.array([-3.,-2.,-0.5,0.5,2.,3.])
    Xt=np.column_stack([xt,np.zeros(len(xt))])
    alias={}
    for arm in ["full","cascade"]:
        r,path=train(arm,X,abs(x))
        y=r.graph.eval_batch(Xt)
        alias[arm]=dict(path=path,law=r.math_expression,train_max_error=r.graph.measured_max_err,
            predictions=y.tolist(),abs_world_mae=float(np.mean(abs(y-abs(xt)))),
            square_world_mae=float(np.mean(abs(y-xt*xt))))
    times=np.median(np.array([r["train_ns"] for r in totals]),axis=2).sum(axis=0)
    print("ns",times,"ratio",times[0]/times[1],"changed",sum(r["changed"] for r in totals))
    print(alias)
    (OUT/"stress.json").write_text(json.dumps(dict(results=totals,alias_x=xt.tolist(),alias=alias),indent=1)+"\n")


if __name__=="__main__":
    main()
