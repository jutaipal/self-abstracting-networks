"""Paired controls. The revised selector never sees the last split."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.signal import lfilter

from controls import simulate
from iron import catalog, transfers
from transfer import EDGES, panels, decide, designs
from san.hasa.crossed_response import decide_matched

SOURCES = Path(__file__).resolve().parents[1]
KINDS = ("gaussian","ar85","t3","rotated")


def null_panel(parts, kind, seed):
    rng = np.random.default_rng(seed)
    result = []
    for s,d,x,y in parts:
        noise = np.empty_like(y)
        for i,j in EDGES:
            m = (s==i)&(d==j)
            n = int(m.sum())
            if kind=="gaussian":
                z = rng.standard_normal(n)
            elif kind=="ar85":
                e = rng.standard_normal(n)
                e[1:] *= np.sqrt(1-.85**2)
                z = lfilter([1.],[1.,-.85],e)
            elif kind=="t3":
                z = rng.standard_t(3,n)/np.sqrt(3)
            elif kind=="rotated":
                z = np.roll(y[m],int(rng.integers(1,n)))
                z = (z-z.mean())/z.std()
            else:
                raise ValueError(kind)
            noise[m] = z
        result.append((s,d,x,.25*x/np.std(parts[0][2])+noise))
    return result


def performance(test,coeff,call):
    estimates = designs(test,2)
    selected = call if call in estimates else "common"
    y = test[-1]
    mse = {k:float(np.mean((y-estimates[k]@coeff[k])**2)) for k in ("common",selected)}
    return 1-mse[selected]/mse["common"]


def ablate(detail,key):
    yes = [k for k,d in detail.items() if d[key]]
    return "both" if len(yes)==2 else yes[0] if yes else "unresolved"


def row(parts, historical=None):
    new,detail,coef = decide_matched(*parts[:3])
    assert new!="unidentified"
    if historical is None:
        old,_,base = decide(*parts[:3],2)
        assert all(np.allclose(base[k],coef[k],rtol=1e-10,atol=1e-12) for k in base)
    else:
        old = historical["call"]
    a,b = [performance(parts[-1],coef,k) for k in (old,new)]
    if historical is not None:
        assert abs(a-float(historical["test_mse_gain"]))<1.e-10
    extra = [d[k] for d in detail.values() for k in ("net_bits","p_sign")]
    return (old,new,ablate(detail,"replicated"),ablate(detail,"blocks"),a,b,*extra)


def run(mode):
    reg,frames = catalog()
    with (SOURCES/"controls.tsv").open() as src:
        trials = list(csv.DictReader(src,delimiter="\t"))
    with open(mode+".tsv","w") as file:
        writer = csv.writer(file,delimiter="\t",lineterminator="\n")
        writer.writerow("site kind seed truth amp old new bits_only blocks_only old_gain new_gain site_bits site_p serial_bits serial_p".split())
        for i,keys in enumerate(transfers(reg,frames)):
            name = keys[0][0]
            parts = panels([frames[k] for k in keys],"concurrent")
            if mode=="nulls":
                for j,kind in enumerate(KINDS):
                    for seed in range(95000+1000*i+100*j,95064+1000*i+100*j):
                        data = null_panel(parts,kind,seed)
                        writer.writerow([name,kind,seed,"common",0,*row(data)])
            else:
                assert mode in ("original","fresh")
                for r in trials:
                    if r["site"]!=name:
                        continue
                    seed = int(r["seed"])+(11300 if mode=="fresh" else 0)
                    data = simulate(parts,r["truth"],float(r["amplitude"]),seed)
                    writer.writerow([name,"gaussian",seed,r["truth"],r["amplitude"],
                                     *row(data,r if mode=="original" else None)])
            file.flush()
            print(mode,name,flush=True)


if __name__=="__main__":
    for mode in sys.argv[1:]:
        run(mode)
