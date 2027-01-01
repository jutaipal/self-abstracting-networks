"""Recheck predictions, phase splits, null controls and all joint decisions."""
import csv
import gzip
import math
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from scipy.special import ai_zeros
from scipy.constants import h, hbar, neutron_mass
from observations import read, OUT, mp
from generate import SEEDS, save
from predict import data, xy, UniversalMathGraphProjector
from programs import decode, unpack
import numpy as np


def compressed(name):
    with gzip.open(OUT/(name+".tsv.gz"),"rt") as f:
        yield from csv.DictReader(f, delimiter="\t")


def scores():
    truth = defaultdict(list)
    seen = {}
    for r in compressed("signals"):
        k = (r["seed"],r["block"],r["role"])
        truth[k].append((float(r["y"]),float(r["changed"])))
        for c in "xz":
            if (c=="x" and k[2]=="G") or (c=="z" and k[2]=="Q"):
                continue
            key = (k[0],c,r[c])
            assert seen.setdefault(key,k)==k
    key = lambda r:tuple(r[k] for k in ("seed","block","roles","method","world"))
    summaries = {key(r):r for r in read(OUT/"scores.tsv")}
    count = len(summaries)
    n = 0
    for group,rows in groupby(compressed("predictions"),key=key):
        s,b,roles,method,world = group
        target = [y[int(world=="shift")] for c in roles for y in truth[s,b,c]]
        errs = []
        for i,r in enumerate(rows):
            assert int(r["index"])==i
            errs.append(abs(float(r["predicted"])-target[i]))
        row = summaries.pop(group)
        n += len(errs)
        assert len(errs)==len(target)==int(row["n"])
        assert max(errs)==float(row["max_abs"])
        assert sum(e>1e-10 for e in errs)==int(row["outside"])
        assert math.isclose(math.sqrt(math.fsum(e*e for e in errs)/len(errs)),
                            float(row["rmse"]),rel_tol=1e-12)
    assert not summaries
    print("Rescored",n,"predictions in",count,"groups. No split overlaps on varying coordinates.")
    null = list(compressed("null"))
    for seed in SEEDS:
        e = [max(float(r["test"]),float(r["far"])) for r in null if int(r["seed"])==seed]
        assert len(e)==999
        print("Seed",seed,"null passes",sum(v<=1e-10 for v in e),"of",len(e))
    assert all(not r["selected"] for r in read(OUT/"enumeration.tsv") if r["mode"]!="primary")


def labs():
    for row in read(OUT/"dispersion.tsv"):
        lo,hi,k = [float(row[s]) for s in ("tau_low","tau_high","tau_unit_planck")]
        for sign,word in ((1,"plus"),(-1,"minus")):
            # Distance from model to the measured interval.
            dist = abs(sign*k-min(hi,max(sign*k,lo)))
            assert math.isclose(dist,float(row["intrinsic_allowance_"+word]),rel_tol=1e-12)
    airy = ai_zeros(4)[0]
    for i,row in enumerate(read(OUT/"neutron_diagnostic.tsv"),2):
        value = (airy[0]-airy[i])*math.cbrt(neutron_mass*(9.80507*hbar)**2/2)/h
        assert abs(value-float(row["predicted_Hz"]))<1e-9
    print("Checked two neutron frequencies and both lag signs for eight burst intervals.")


def joint():
    rows = list(compressed("subsets"))
    for key,group in groupby(rows,key=lambda r:(r["mode"],r["order"],r["beta"])):
        cases = {r["subset"]:int(r["passed"]) for r in group}
        assert len(cases)==63+27
        for name,ok in cases.items():
            assert ok == all(cases[part] for part in name.split("|"))
        assert cases["GRB"]==all(v for k,v in cases.items() if k.startswith("burst."))
        assert cases["clocks"]==all(v for k,v in cases.items()
                                     if k.startswith("lab.") and k!="lab.Grenoble")
        assert cases["neutron"]==cases["lab.Grenoble"]
        complete = cases["Q|G|C|clocks|neutron|GRB"]
        assert int(complete)==int(key[0]=="proper" and (key[1]=="2" or key[2]=="0"))
    assert len(rows)==7*2*3*90
    print("Checked",len(rows),"decisions. Every joint decision equals the conjunction of its parts.")


def stress():
    # Post hoc. Finite graph accuracy outside the nominated radius range.
    rows = []
    for seed in SEEDS:
        d = data(seed)
        fit = UniversalMathGraphProjector(implicit_n_iters=12).fit_empirical
        g = fit(*xy(d["fit"],"G")).graph
        q = fit(*xy(d["fit"],"Q")).graph
        _,_,w = unpack(next(r["packet"] for r in read(OUT/"packets.tsv")
                      if r["scheme"]=="share" and int(r["seed"])==seed),3)
        z = 10.**-np.arange(1,21)
        y = g.eval_batch(z[:,None])
        signal = q.eval_batch((10*y)[:,None])
        for j in range(len(z)):
            v = mp.mpf(10)**(-j-1)
            exact = mp.cos(10*mp.sqrt(v))
            alt = decode(w,mp.mpf(10),v,True,("cx","rz"))
            assert abs(exact-alt)<mp.mpf("1e-70")
            rows.append(dict(seed=seed, z=z[j], x=10, gr_graph=y[j],
                             gr_abs=abs(y[j]-float(mp.sqrt(v))),
                             mixed_abs=abs(signal[j]-float(exact)), mp_abs=mp.nstr(abs(exact-alt),10)))
    save("stress.tsv",rows)
    print("Checked 20 additional small metric coefficients per seed, outside the primary score.")


if __name__=="__main__":
    assert __debug__
    scores()
    labs()
    joint()
    stress()
