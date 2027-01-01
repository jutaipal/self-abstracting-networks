"""Counterfactual crossover on the real logger schedule, simulated responses only."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import numpy as np
from san.hasa.source_detector import choose_crossing,rank,decide,designs
from san.hasa.gates import Tier0Gatekeeper

N=6
TRUTHS=("source","detector","both","common")
i=np.arange(N)


def generate(seed,truth,amp,covariate,shift):
    rng=np.random.default_rng(seed)
    a,b=rng.normal(size=(2,N))
    a=(a-a.mean())/a.std()
    b=(b-b.mean())/b.std()
    panels=[]
    fixed=[]
    # Time is the sampling unit. Keep all contemporaneous channels together.
    starts=(0,1600,3000,4300)
    for k,(start,length) in enumerate(zip(starts,(768,384,384,384))):
        t=start+rng.integers(0,512)
        x=np.repeat(covariate[t:t+length],N)
        order=rng.permutation(np.resize([0,shift,3] if k<3 else [2,4,5],length))
        s=np.tile(i,length)
        d=(s+np.repeat(order,N))%N
        error=rng.normal(size=len(x))
        def outcome(det):
            beta=.4+amp*(a[s]*(truth in ("source","both"))+b[det]*(truth in ("detector","both")))
            return beta*x+error
        fixed.append((s,s,x,outcome(s)))
        panels.append((s,d,x,outcome(d)))
    assert set(zip(panels[0][0],panels[0][1])).isdisjoint(zip(panels[-1][0],panels[-1][1]))
    return panels,fixed


def main():
    g=np.load("lab_grid.npz")
    temp=np.diff(g["obs"][:,6])
    cov=(temp-temp[:1500].mean())/temp[:1500].std()
    shift=choose_crossing(N)
    ranks=[rank(np.tile(i,2),np.r_[i,(i+k)%N],N) for k in range(N)]
    print("assignment ranks",ranks,"chosen additional shift",shift,flush=True)
    counts=Counter()
    with open("crossings.tsv","w") as f:
        print("seed","amplitude","truth","fixed","stock","forecast","source_bits","detector_bits",
              "selected_mse","common_mse","source_mse","detector_mse","both_mse",sep="\t",file=f)
        for amp,truth in product((.55,.15),TRUTHS):
            if truth=="common" and amp==.15:
                continue
            for seed in range(409700,409764):
                panels,fixed=generate(seed,truth,amp,cov,shift)
                fixed_call=decide(*fixed[:3],N)[0]
                assert fixed_call=="unidentified"
                stock=decide(*panels[:3],N,gate_type=Tier0Gatekeeper)[0]
                call,detail,coeff=decide(*panels[:3],N)
                # Only now evaluate the new, never fitted assignment edges.
                held=panels[3]
                mse={k:float(np.mean((held[-1]-x@coeff[k])**2)) for k,x in designs(held,N).items()}
                counts[amp,truth,call]+=1
                print(seed,amp,truth,fixed_call,stock,call,detail["source"][1],detail["detector"][1],
                      mse.get(call,mse["common"]),*mse.values(),sep="\t",file=f)
            f.flush()
            print(amp,truth,{k[2]:v for k,v in counts.items() if k[:2]==(amp,truth)},flush=True)


if __name__=="__main__":
    main()
