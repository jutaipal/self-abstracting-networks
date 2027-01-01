"""Independent arithmetic checks, invariants, paired replay and leakage controls."""
from itertools import product
from pathlib import Path
import csv
import json

import numpy as np

from benchmark import KINDS, null_panel, row
from controls import simulate
from iron import catalog, transfers
from transfer import panels, designs
from san.hasa.crossed_response import decide_matched, sign_probability


def check_tails():
    rng = np.random.default_rng(1781)
    count = 0
    for n in range(1,13):
        for z in (rng.normal(size=n),rng.integers(-2,3,size=n),np.zeros(n)):
            null = np.array(list(product((-1,1), repeat=n)))@z
            p = np.mean(abs(null)>=abs(z.sum())-1e-10)
            assert sign_probability(z)==p
            count += 1
    assert sign_probability(np.ones(20))==2**-19
    return count+1


def check_costs(parts, detail):
    for j,family in enumerate(("source","detector")):
        info = detail[family]
        # Direct constrained least squares, two intercepts and one common slope.
        for split, expected in zip(parts[1:3],info["split_bits"]):
            use = split[1-j]==0
            u,x,y = (split[k][use] for k in (j,2,3))
            mat = np.column_stack([np.ones(len(x)),u,x])
            def rss(c):
                target = y-c*x*(u==0)
                fit = mat@np.linalg.lstsq(mat,target,rcond=None)[0]
                return np.sum((target-fit)**2)
            actual = .5*len(x)*np.log2(rss(0)/rss(info["delta"][0]))
            np.testing.assert_allclose(expected,actual,rtol=1e-10,atol=1e-9)


def check_invariants(parts):
    call, detail, coeff = decide_matched(*parts[:3])
    assert call!="unidentified"
    check_costs(parts,detail)
    for a,b in product((False,True),repeat=2):
        relabeled = [(1-s if a else s,1-d if b else d,x,y) for s,d,x,y in parts]
        value,diag,_ = decide_matched(*relabeled[:3])
        assert call==value
        for k in detail:
            assert detail[k]["p_sign"]==diag[k]["p_sign"]
            np.testing.assert_allclose(detail[k]["net_bits"],diag[k]["net_bits"],atol=1e-9)
    swapped = [(d,s,x,y) for s,d,x,y in parts]
    label,rev,_ = decide_matched(*swapped[:3])
    assert label==dict(source="detector",detector="source").get(call,call)
    assert rev["detector"]==detail["source"] and rev["source"]==detail["detector"]
    s,d,x,y = parts[3]
    perturbed = parts[:3]+[(s,d,x,1000-y)]
    # Columns 4 and 5 are outcome-dependent scores. All four decision labels
    # and all four evidence values must be invariant to test responses.
    before, after = row(parts), row(perturbed)
    assert before[:4]==after[:4] and before[6:]==after[6:]
    predictions = {k:a@coeff[k] for k,a in designs(parts[3],2).items()}
    def losses(target):
        return {k:np.mean((target-v)**2) for k,v in predictions.items()}
    base, changed = losses(y), losses(perturbed[-1][-1])
    assert base["common"]!=changed["common"]
    for j,label in enumerate(before[:2]):
        key = label if label in coeff else "common"
        for stats,record in ((base,before),(changed,after)):
            np.testing.assert_allclose(record[4+j],1-stats[key]/stats["common"],atol=1e-12)
    again,diag,coef = decide_matched(*perturbed[:3])
    assert again==call and diag==detail
    assert all(np.array_equal(coef[k],v) for k,v in coeff.items())
    fixed = [(s,s,x,y) for s,d,x,y in parts]
    assert decide_matched(*fixed[:3])[0]=="unidentified"
    flat = [(s,d,x*0,y) for s,d,x,y in parts]
    assert decide_matched(*flat[:3])[0]=="unidentified"
    short = parts[:3].copy()
    s,d,x,y = short[2]
    short[2] = s,d,np.where(s==1,0.,x),y
    assert not decide_matched(*short)[1]["source"]["identifiable"]
    short[2] = s,d,x,np.full_like(y,np.nan)
    try:
        decide_matched(*short)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite response not rejected")
    return call


def main():
    tests = dict(tail_checks=check_tails(), replayed=0, invariants={})
    reg,frames = catalog()
    for i,keys in enumerate(transfers(reg,frames)):
        name = keys[0][0]
        parts = panels([frames[k] for k in keys],"concurrent")
        tests["invariants"][name] = [check_invariants(parts)]
        for table in ("original","fresh","nulls"):
            with Path(table+".tsv").open() as src:
                records = list(csv.DictReader(src,delimiter="\t"))
            for r in records:
                if r["site"]!=name:
                    continue
                if table=="nulls":
                    if int(r["seed"])!=95000+i*1000+100*KINDS.index(r["kind"]):
                        continue
                    trial = null_panel(parts,r["kind"],int(r["seed"]))
                else:
                    if int(r["seed"])!=(71800 if table=="original" else 83100)+i*100:
                        continue
                    trial = simulate(parts,r["truth"],float(r["amp"]),int(r["seed"]))
                    if table=="fresh":
                        tests["invariants"][name].append(check_invariants(trial))
                assert list(map(str,row(trial)))==list(r.values())[5:]
                tests["replayed"] += 1
    assert tests["replayed"]==54
    Path("verified.json").write_text(json.dumps(tests,indent=1)+"\n")
    print(tests)


if __name__=="__main__":
    main()
