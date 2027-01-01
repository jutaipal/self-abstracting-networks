"""Invariants and independent calculations for the sparse design."""
import json
from pathlib import Path

import numpy as np

from controls import simulate
from experiment import measure, stress
from iron import catalog,transfers
from transfer import panels
from san.hasa.crossed_response import decide_matched, sign_probability
from san.hasa.stratified_response import decide_stratified,_groups


def independent_sites(parts):
    # Alternate implementation using a list for each temperature stratum.
    vals = []
    total = 0.
    for (s,d,x,y),n in zip(parts[:3],(12,4,4)):
        edges = []
        for i in (0,1):
            ix = np.flatnonzero((s==i)&(d==0))
            bins = [[] for _ in range(n)]
            for j,k in enumerate(sorted(ix,key=lambda v:x[v])):
                block,r = divmod(j,n)
                bins[n-1-r if block%2 else r].append(k)
            edges.append(bins)
        for a,b in zip(*edges):
            def fit(idx):
                z = x[idx]-x[idx].mean()
                return z@z,z@y[idx]
            l,u = fit(a)
            r,v = fit(b)
            if min(l,r)>0:
                total += l*r/(l+r)
                vals.append((u*r-v*l)/(l+r))
            else:
                vals.append(0.)
    return total,sign_probability(vals)


def invariant(p):
    record = measure(p)
    call,detail,coef = decide_stratified(*p[:3])
    old,_,other = decide_matched(*p[:3])
    assert record[:2]==(old,call)
    assert all(np.array_equal(coef[k],other[k]) for k in coef)
    # Only the two outcome-dependent test gains can change.
    s,d,x,y = p[3]
    changed = measure(p[:3]+[(s,d,x,-y+100)])
    assert record[:5]==changed[:5] and record[7:]==changed[7:]
    for j in (0,1):
        if record[j]!="unresolved":
            assert record[5+j]!=changed[5+j]
    for i in (0,1):
        q = [tuple(1-a if k==i else a for k,a in enumerate(data)) for data in p[:3]]
        v,h,_ = decide_stratified(*q)
        assert v==call
        for k in h:
            assert h[k]["route"]==detail[k]["route"]
            np.testing.assert_allclose(h[k]["net_bits"],detail[k]["net_bits"],atol=1e-9)
    swapped = [(d,s,x,y) for s,d,x,y in p[:3]]
    v,h,_ = decide_stratified(*swapped)
    assert dict(source="detector",detector="source").get(call,call)==v
    assert h["source"]==detail["detector"] and h["detector"]==detail["source"]
    fixed = [(s,s,x,y) for s,d,x,y in p[:3]]
    assert decide_stratified(*fixed)[0]=="unidentified"
    flat = [(s,d,x*0,y) for s,d,x,y in p[:3]]
    assert decide_stratified(*flat)[0]=="unidentified"
    lack = [(s,d,np.where(s==1,0.,x),y) for s,d,x,y in p[:3]]
    assert decide_stratified(*lack)[0]=="unidentified"
    if detail["source"]["route"]=="stratified":
        info,prob = independent_sites(p)
        a = detail["source"]
        np.testing.assert_allclose(info/sum(a["information"]),a["stratified_fraction"])
        assert prob==a["stratified_p"]
    return [v["route"] for v in detail.values()]


def main():
    reg,frames = catalog()
    tests = {}
    for n in (4,12):
        for m in (3,22,23,78,4096):
            x = np.random.default_rng(m).integers(-4,5,m)
            for flag in (True,False):
                g = _groups(x,n,flag)
                assert len(g)==m and min(g)>=0 and max(g)<n
                assert np.ptp(np.bincount(g,minlength=n))<=1
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        p = panels([frames[k] for k in keys],"concurrent")
        routes = invariant(p)
        count = 1
        for truth in ("common","source","detector","both"):
            for amp in (.55,.15):
                seed = 141000+1000*i
                sim = simulate(p,truth,amp,seed)
                assert measure(sim)==measure(simulate(p,truth,amp,seed))
                assert invariant(sim)==routes
                count += 1
        dependent = stress(p,"ar97",160000+10000*i+4000)
        assert invariant(dependent)==routes
        tests[site] = dict(cases=count+1,routes=routes)
    Path("checks.json").write_text(json.dumps(tests,indent=1)+"\n")
    print(tests)


if __name__=="__main__":
    main()
