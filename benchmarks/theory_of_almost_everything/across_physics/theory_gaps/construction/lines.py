"""Conditional cost of matching three given spectral lines to a missing fourth."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import json

import numpy as np
from codec import programs, spectral, save, audit, best

PREV = Path(__file__).resolve().parent.parent/"roles"/"spectra"
FRESH = "He C N O Ne Na Ar K".split()
OLD = "H Fe Mg Ca Ti Cr Co Ni".split()
E = (1000,10000,100000,1000000)
B = [40,48,64]


def panels(atoms):
    data = []
    for a in atoms:
        fn = PREV/(a+"_diamond.jsonl")
        if not fn.exists():
            continue
        for line in fn.read_text().splitlines():
            row = json.loads(line)
            assert row["atom"]==a and row["order"]==["01","02","13","23"]
            data.append([round(10**13/Fraction(w)) for w,_,_ in row["observations"]])
    a = np.array(data,dtype=np.int64)
    return a[:,:3],a[:,3]


def learn(x,y):
    cand = {signs:x@signs for signs in product([-1,1],repeat=3)}
    menu = programs(cand)
    score = {str(k):int(np.sum(abs(cand[k]-y))) for k in menu}
    winner = min(menu,key=lambda k:score[str(k)])
    return winner,score


def main():
    assert __debug__ and not set(FRESH)&set(OLD)
    train,y0 = panels(OLD)
    signs,scores = learn(train,y0)
    assert signs.count(-1)==1
    header = "10"+"".join("1" if s<0 else "0" for s in signs)
    x,y = panels(FRESH)
    n = len(y)
    assert n==66 and len(train)==237
    p = x@signs
    summary = dict(old=len(train),fresh=n,training_L1=scores,signs=signs,budgets=B,profiles={})
    rows = []
    for seed in [842021,842057]:
        rng = np.random.default_rng(seed)
        perm = np.argsort(rng.random(x.shape),axis=1)
        shuffled = np.take_along_axis(x,perm,axis=1)
        mapping = np.argmax(perm==signs.index(-1),axis=1)
        paid = spectral(shuffled,mapping,True)
        wrong = shuffled@signs
        assert np.array_equal(p,paid)
        index = "11"+"".join(format(v,"02b") for v in mapping)
        tests = {}
        for e in E:
            a = audit(x,y,e,{"known":(header,p)},True)
            b = audit(shuffled,y,e,{"hidden":(header,wrong),"paid":(index,paid)},True)
            assert a["zero"]==b["zero"] and a["literal"]==b["literal"]
            rates = {**a,**b}
            # A competing null keeps the same inputs and targets. Permute
            # slots within panels only, including equal-wavelength cases.
            tests[e] = dict(costs=rates,
                best={k:best(rates,["literal","zero",k],n,B) for k in ["known","hidden","paid"]},
                within_without_corrections=[int(np.sum(abs(z-y)<=e)) for z in [p,wrong]])
        summary["profiles"][seed]=tests
        # 999 draws with a full independently random assignment per panel
        # test the sharp slot-exchangeability null, not a physical p-value.
        ids = rng.integers(0,3,(999,n))
        pred = x.sum(axis=1)-2*x[np.arange(n),ids]
        observed = int(np.sum(abs(p-y)))
        vals = np.sum(abs(pred-y),axis=1)
        summary[f"rank_{seed}"] = int(1+np.sum(vals<=observed))
        save(f"assignments_{seed}.json",vals.tolist())
        rows.extend([[seed,j,*x[j].tolist(),int(y[j]),int(mapping[j]),int(p[j]),int(wrong[j])]
                     for j in range(n)])
    save("panels.json",rows)
    save("lines.json",summary)
    print("Signed instruction",signs,"panels",n)


if __name__=="__main__":
    main()
