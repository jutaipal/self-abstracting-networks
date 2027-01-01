"""Frozen H-ASA retention challenge. No cutoffs chosen on these outcomes."""
import csv
import numpy as np
from controls import simulate
from experiment import NOISE,stress,performance,label
from iron import catalog,transfers
from transfer import panels
from san.hasa.stratified_response import decide_augmented


def challenges(p):
    for seed in range(210000,210128):
        for truth in ("source","detector","both"):
            yield "gaussian",seed,truth,simulate(p,truth,.55,seed)
    for j,kind in enumerate(NOISE):
        for rep in range(256):
            seed = 220000+1000*j+rep
            z = stress(p,kind,seed)
            yield kind,seed,"common",z
            if rep<64:
                for truth in (("detector","both") if kind=="ar85" else ("detector",)):
                    a = .55*(-1)**(seed%2) if truth=="both" else 0.
                    b = .55*(-1)**((seed//2)%2)
                    yield kind,seed,truth,[(s,d,x,y+(a*(1-2*s)+b*(1-2*d))*x/np.std(p[0][2]))
                                            for s,d,x,y in z]


def main():
    reg,frames = catalog()
    keys, = [k for k in transfers(reg,frames) if k[0][0]=="ISCA"]
    p = panels([frames[k] for k in keys],"concurrent")
    with open("challenge.tsv","w") as f:
        w = csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow("kind seed truth matched stratified augmented matched_gain gain".split())
        for kind,seed,truth,data in challenges(p):
            aug,check,coef = decide_augmented(*data[:3])
            base = label(check,"matched")
            yes = [k for k,d in check.items() if d["stratified_decision"]]
            alt = "both" if len(yes)==2 else yes[0] if yes else "unresolved"
            assert base==aug or base=="unresolved" or aug=="both"
            w.writerow([kind,seed,truth,base,alt,aug,performance(data[3],coef,base),
                        performance(data[3],coef,aug)])


if __name__=="__main__":
    main()
