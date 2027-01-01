"""Evaluate union on the recorded decisions and check it via direct paired runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import trial, performance, POWER
from iron import catalog, transfers
from scores import load
from transfer import MODES,panels
from san.hasa.stratified_response import decide_augmented


def state(call):
    return {"unresolved":0,"source":1,"detector":2,"both":3}[call]


def summarize(t):
    out = []
    for (group,kind,truth,amp),g in t.groupby(["set","kind","truth","amp"]):
        true = state(truth) if truth!="common" else 0
        s = dict(cohort=group,kind=kind,truth=truth,amp=amp,n=len(g))
        for key in ("matched","stratified","augmented"):
            calls = g[key].map(state)
            s[key+"_exact"] = int((calls==true).sum())
            s[key+"_fp"] = int(((calls & ~true)!=0).sum())
        s["added_false"] = int(((g.augmented.map(state)&~g.matched.map(state)&~true)!=0).sum())
        s["lost_exact"] = int(((g.matched.map(state)==true)&(g.augmented.map(state)!=true)).sum())
        s["worse"] = int((g.gain<g.matched_gain-1e-12).sum())
        s["mean_delta_gain"] = float((g.gain-g.matched_gain).mean())
        out.append(s)
    return pd.DataFrame(out)


def direct(parts):
    call,diagnostics,coeff = decide_augmented(*parts[:3])
    for i in (0,1):
        flip = [tuple(1-v if j==i else v for j,v in enumerate(data)) for data in parts[:3]]
        assert decide_augmented(*flip)[0]==call
    s,d,x,y = parts[-1]
    altered = parts[:3]+[(s,d,x,-y+100)]
    alt,detail,beta = decide_augmented(*altered[:3])
    assert alt==call and detail==diagnostics and all(np.array_equal(v,beta[k]) for k,v in coeff.items())
    return call,performance(parts[-1],coeff,call)


def main():
    x = load(".").rename(columns={"revised":"stratified"})
    a,b = x.matched.map(state), x.stratified.map(state)
    assert (((a|b)==a)|((a|b)==b)).all()
    x["augmented"] = np.where((a|b)==a,x.matched,x.stratified)
    x["gain"] = np.where((a|b)==a,x.matched_gain,x.gain)
    test = pd.read_csv("challenge.tsv",sep="\t")
    assert len(test)==2368
    assert (test.augmented.map(state)==(test.stratified.map(state)|test.matched.map(state))).all()
    test["set"] = np.where(test.seed<220000,"extra_iid","extra_stress")
    test["amp"] = np.where(test.truth=="common",0.,.55)
    assert set(test.seed).isdisjoint(x.seed)
    result = summarize(pd.concat((x,test),ignore_index=True))
    result.to_csv("final.tsv",sep="\t",index=False)
    reg,frames = catalog()
    prev = json.loads(Path("observed.json").read_text())
    audit = {}
    for keys in transfers(reg,frames):
        name = keys[0][0]
        dfs = [frames[k] for k in keys]
        obs = {}
        for mode in MODES:
            call,gain = direct(panels(dfs,mode))
            rec = prev[name][mode]
            assert state(call)==(state(rec["matched"])|state(rec["revised"]))
            obs[mode] = dict(augmented=call,test_gain=gain)
        parts = panels(dfs,"concurrent")
        # All discrepancies between variants. Include one unchanged run per site.
        sample = x[x.site==name]
        selected = pd.concat([sample[sample.matched!=sample.stratified],sample.iloc[:1]])
        for r in selected.itertuples():
            p = trial(parts,r.kind,r.seed,r.truth,r.amp,r.set)
            call,gain = direct(p)
            assert call==r.augmented and abs(gain-r.gain)<1.e-10
        audit[name] = dict(real=obs,directly_checked=len(selected))
    Path("audit.json").write_text(json.dumps(audit,indent=1,allow_nan=False)+"\n")
    print(audit)


if __name__=="__main__":
    main()
