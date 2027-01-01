"""Reread the verified measurements. Exercise invariants and observed outcomes."""
import json
from pathlib import Path
import numpy as np

from run_panels import (ROOT, catalog, transfers, panels, draw, average, scenarios, SITES,
                        stress, performance, CrossingPeelers, combine)
from transfer import MODES, transfer
from field_replay import encode
from generic_check import VERSIONS, opened, generate
from san.hasa.peeler_response import decide_with_peeler
from san.hasa.serial_topology import innovations, lag_model

SWAP = dict(source="detector",detector="source")


def column_check():
    rng = np.random.default_rng(4095)
    x = rng.normal(size=110)
    for orders in ((0,),(1,),(2,),(4,)):
        a = lag_model(x-x.mean(),orders)
        t = np.arange(len(a),len(x))
        expected = x[t].copy()
        for j,w in enumerate(a):
            expected -= w*x[t-j-1]
        np.testing.assert_allclose(innovations(x,a),expected-expected.mean(),atol=1e-12)
    # Test explicit filters with two interleaved, independently reset series.
    folds = [list(generate(seed,(.85,))) for seed in (407,408)]
    groups = tuple(np.tile([0,1],192) for _ in range(3))
    args = []
    for a,b in zip(*folds,strict=True):
        u = np.stack([a[0],b[0]],axis=1).reshape(-1,2)
        r = np.stack([a[1],b[1]],axis=1).reshape(-1)+u[:,0]*u[:,1]
        args.extend([u,r])
    for name,cls in VERSIONS[1:]:
        def check(values,ids):
            m = opened(cls,values[0])
            report = m.recover_from_dormant(*values,series=ids,retention_budget_B=4)
            assert any(v.kind=="dormant_pair_prod" for v in report.recovered)
            return m.serial_diagnostics_,report.to_dict()
        d1,r1 = check(args,groups)
        idx = np.argsort(groups[0],kind="stable")
        d2,r2 = check([v[idx] for v in args],tuple(g[idx] for g in groups))
        assert r1==r2
        np.testing.assert_allclose([r["p"] for r in d1],[r["p"] for r in d2],atol=1e-12)
        # Outcome changes on confirmation cannot choose lags or screen candidates.
        changed = args.copy()
        changed[-1] = args[-1]*2
        d3,_ = check(changed,groups)
        assert [(v["indices"],v["orders"]) for v in d1]==[(v["indices"],v["orders"]) for v in d3]


def verify(parts,site):
    engine = CrossingPeelers(parts[:3])
    i = SITES.index(site)
    count = 0
    for key in [("paired",510000+1000*i,t,.15,"gaussian") for t in ("source","detector","both")]+[
                ("joint",531000+10000*i,"both",.55,"ar85"),("control",534000+10000*i,"common",0.,"ar97")]:
        data = draw(parts,key,key[1])
        call,diag,beta = decide_with_peeler(*data[:3],cache=engine)
        assert call==combine(diag["baseline"],diag["peelers"]["adaptive"])
        repeated = draw(parts,key,key[1])
        for a,b in zip(average(parts,key,data),average(parts,key,repeated),strict=True):
            np.testing.assert_array_equal(a[-1],b[-1])
        assert decide_with_peeler(*repeated[:3],cache=engine)[:2]==(call,diag)
        s,d,x,y = data[3]
        other = data[:3]+[(s,d,x*3,-y+40)]
        q,info,b = decide_with_peeler(*other[:3],cache=engine)
        assert q==call and diag==info and all(np.array_equal(v,b[k]) for k,v in beta.items())
        if call!="unresolved":
            assert performance(data[3],beta,call)!=performance(other[3],b,call)
        for j in (0,1):
            alt = [tuple(1-v if k==j else v for k,v in enumerate(row)) for row in data[:3]]
            changed = CrossingPeelers(alt)
            labels,stats = changed.evaluate(alt)
            assert labels==diag["peelers"]
            for name in stats:
                for term in stats[name]:
                    a,b = stats[name][term],diag["evidence"][name][term]
                    np.testing.assert_allclose(a["p"],b["p"],atol=1e-12)
        swap = [(d,s,x,y) for s,d,x,y in data[:3]]
        swapped = CrossingPeelers(swap).evaluate(swap)[0]
        assert swapped=={k:SWAP.get(v,v) for k,v in diag["peelers"].items()}
        assert decide_with_peeler(*[(s,s,x,y) for s,d,x,y in data[:3]])[0]=="unidentified"
        assert decide_with_peeler(*[(s,d,x*0,y) for s,d,x,y in data[:3]])[0]=="unidentified"
        count += 1
    return count


def main():
    column_check()
    reg,frames = catalog()
    archive = json.loads((ROOT.parent.parent/"results.json").read_text())
    previous = json.loads((ROOT/"real.json").read_text())
    out = {}
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        assert site==SITES[i]
        dfs = [frames[k] for k in keys]
        out[site] = {}
        for mode in MODES:
            parts = panels(dfs,mode)
            call,diag,beta = decide_with_peeler(*parts[:3])
            assert diag["baseline"]==previous[site][mode]["primary"]
            old = archive[site]
            assert transfer(dfs,mode,201900+i,old["alpha"])==old["transfer"][mode]
            assert old["hasa"][mode]["coeff"]=={k:v.tolist() for k,v in beta.items()}
            record = dict(selected=call,baseline=diag["baseline"],fixed=diag["peelers"]["fixed"],
                          adaptive=diag["peelers"]["adaptive"],details=diag["evidence"],
                          transfer_reproduced=True,gain=performance(parts[3],beta,call))
            out[site][mode] = record
            print(site,mode,call,record["fixed"],record["adaptive"],flush=True)
            if mode=="concurrent":
                out[site]["verified"] = verify(parts,site)
                if site=="FRME":
                    alarm = stress(parts,"ar97",164049)
                    selected,report,_ = decide_with_peeler(*alarm[:3])
                    out[site]["alarm"] = dict(call=selected,detail=report)
    assert set(out)==set(SITES)
    Path("measurements.json").write_text(json.dumps(out,default=encode,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
