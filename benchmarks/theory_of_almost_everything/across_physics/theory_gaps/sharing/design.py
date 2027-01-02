"""Search all signed subsets, withholding the answer and all measurements."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine

SEEDS = (852013,852041)


def search(n,shift,r,d,unrestricted=False):
    # z_j is a binary factor. Give the nuisance every proper subproduct.
    x = np.array(list(product((0,1),repeat=n)),dtype=int)
    terms = np.array([np.prod(x[:,mask.astype(bool)],axis=1,dtype=int) for mask in x]).T
    nuisance = terms if unrestricted else terms[:,:-1]
    label = [0,1,1]
    actions = {}
    def add(i,sign):
        def step(state):
            prev,coef = state
            if i<=prev:
                return None
            new = coef.copy()
            new[i]=sign
            return i,new
        return step
    for i in range(len(x)):
        for s in [-1,1]:
            actions[s*(i+1)] = add(i,s)
    def read(state):
        c = state[1]
        if not c.any() or np.any(c@nuisance):
            return None
        scale = c@terms[:,-1]
        v = scale*np.array([0,-shift,shift])
        width = np.sum(abs(c))*r+abs(scale)*d
        return v-width,v+width
    # At most one sensor plus 2m extensions for each of 3^m signed subsets.
    probes = Engine.probes((-1,np.zeros(len(x),dtype=int)),actions,{"read":read},
                           depth=len(x),limit=(1+2*len(x))*3**len(x))
    design = Engine.design(label,probes,radius=0)
    # Check the lower bound independently with an integer inverse of
    # the Boolean monomial matrix, and an explicit null witness for each omission.
    inv = np.zeros_like(terms)
    for a,mask in enumerate(x):
        for b,sub in enumerate(x):
            if np.all(sub<=mask):
                inv[a,b] = (-1)**int(sum(mask-sub))
    assert np.array_equal(terms@inv,np.eye(len(x),dtype=int))
    assert np.all(abs(inv[-1])==1)
    for j in range(len(x)):
        coeff = inv[:,j]*inv[-1,j]
        assert coeff[-1]==1
        assert not np.delete(terms@coeff,j).any()
    info = dict(n=n,shift=shift,r=r,d=d,free=unrestricted,probes=len(probes),
                answer=None,certificates=inv.T.tolist())
    if design.indices:
        p, = [probes[j] for j in design.indices]
        c = np.zeros(len(x),int)
        for op in p.word:
            c[abs(op)-1] = 1 if op>0 else -1
        c*=int(c[-1])
        assert np.array_equal(c,inv[-1])
        info["answer"] = dict(c=c.tolist(),cells=len(p.word),margin=design.gap)
    return info


def simulate(seed,c):
    rng=np.random.default_rng(seed)
    rows = []
    n=256
    x=np.array(list(product((0,1),repeat=3)),dtype=int)
    basis = np.array([np.prod(x[:,m.astype(bool)],axis=1,dtype=int) for m in x[:-1]]).T
    for h,unmodelled in [(0,0),(30,0),(-30,0),(0,30)]:
        v = rng.integers(-50,51,(n,7))@basis.T + 1000
        g = rng.integers(-3,4,n)
        v[:,-1] += h+unmodelled+g
        y = v + rng.integers(-1,2,v.shape)
        test = y@c
        calls = np.sign(test)*(abs(test)>11)
        assert np.all(calls==np.sign(h+unmodelled))
        for line,t,call in zip(y,test,calls):
            rows.append([h,unmodelled,*line.tolist(),int(t),int(call)])
    return rows


def main():
    assert __debug__
    Path("results").mkdir(exist_ok=True)
    tasks={name:search(*args) for name,args in {
        "pair":(1,30,1,3),"rectangle":(2,30,1,3),"crossed":(3,30,1,3),
        "touch":(3,22,1,3),"free_apparatus":(3,30,1,3,True)}.items()}
    assert [t["answer"] and t["answer"]["cells"] for t in tasks.values()]==[2,4,8,None,None]
    c=np.array(tasks["crossed"]["answer"]["c"])
    for seed in SEEDS:
        np.savetxt(f"results/sim_{seed}.csv",simulate(seed,c),fmt="%d",delimiter=",",
                   header="signal,apparatus,y000,y001,y010,y011,y100,y101,y110,y111,D,call",comments="")
    Path("results/design.json").write_text(json.dumps(tasks,indent=1)+"\n")
    print("Certified costs and collisions for all five menus",c.tolist())


if __name__=="__main__":
    main()
