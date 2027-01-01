"""Recalculate all held-out block scores and summary contrasts from saved predictions."""
from pathlib import Path
from collections import Counter
from csv import DictReader
import json
import sys
import numpy as np
from check_entry import save
from layer1_trial import SEEDS,F,S,C,N,W
from layer1_views import BASE,SIMPLE,GROUP,FULL


def load(path):
    with path.open() as f:
        return list(DictReader(f,delimiter="\t"))


def audit(out):
    pooled=[]
    all_sources=set()
    all_hashes=set()
    decisions=[]
    timing=[]
    shape=[]
    for seed in SEEDS:
        get=lambda k:load(out/f"{seed}_{k}.tsv")
        manifest=get("sources")
        assert Counter(r["split"] for r in manifest)==dict(fit=F,screen=S-F,confirm=C-S,test=N-C)
        named={r["source"] for r in manifest if r["split"]=="test"}
        all_sources.update(r["source"] for r in manifest)
        all_hashes.update(r["sha256"] for r in manifest)
        log=json.loads((out/f"{seed}.json").read_text())
        assert log["reconstruction"]<1e-10 and sorted(log["kept"]+log["dormant"])==list(range(10))
        shape.append([len(log["kept"]),log["reconstruction"]])
        scores=get("scores")
        test=get("test")
        gates=get("choices")
        tasks=list(dict.fromkeys(r["task"] for r in test))
        assert len(tasks)==9 and len(gates)==len(tasks)*4
        for t in tasks:
            rows=[r for r in test if r["task"]==t]
            assert {r["source"] for r in rows}==named and len(rows)==len(named)
            col=lambda k:np.array([float(r[k]) for r in rows])
            rare=col("event").astype(bool)
            for g in (r for r in gates if r["task"]==t):
                ok=g["accepted"]=="True"
                assert ok==(float(g["p"])<=0.05 and float(g["delta"])>0)
                assert g["selected"]==(g["proposed"] if ok else g["base"])
                assert g["base"] in BASE
                family=dict(baseline=BASE,simple=SIMPLE,group_policy=GROUP,policy=FULL)[g["policy"]]
                assert g["proposed"] in family
                assert np.array_equal(col(g["policy"]),col(g["selected"]))
            costs=[r for r in scores if r["task"]==t]
            assert len(costs)==17==len(set(r["view"] for r in costs))
            for r in costs:
                diff=(col(r["view"])-col("target"))**2
                assert abs(diff.mean()-float(r["mse"]))<1e-11
                assert abs(diff[rare].sum()-float(r["rare_sse"]))<1e-9
                assert int(r["rare_n"])==rare.sum() and int(r["n"])==len(named)*3*W
        pooled.extend(scores)
        timing.extend(get("timing"))
        decisions.extend(gates)
    assert len(all_hashes)==len(all_sources)==N*len(SEEDS)
    print("sources",len(all_sources),"test per task",(N-C)*len(SEEDS))
    print("kept per seed",[a for a,b in shape],"max reconstruction error",max(b for a,b in shape))
    views=list(dict.fromkeys(r["view"] for r in pooled))
    summaries=[]
    table={}
    for t in tasks:
        for v in views:
            matched=[r for r in pooled if r["task"]==t and r["view"]==v]
            values=lambda k:np.array([float(r[k]) for r in matched])
            assert len(matched)==len(SEEDS)
            loss=values("mse")
            table[t,v]=loss
            summaries.append(dict(task=t,view=v,rmse=float(np.sqrt(loss.mean())),
                value_rmse=float(np.sqrt(values("sse").sum()/values("n").sum())),
                outside=int(values("outside").sum()),rare_rmse=float(np.sqrt(
                    values("rare_sse").sum()/values("rare_n").sum())),
                worst=float(values("max_error").max())))
    save(out/"summary.tsv",summaries)
    print("Block RMSE")
    print("task",*views)
    for t in tasks:
        print(t,*[round(float(np.sqrt(table[t,v].mean())),4) for v in views])
    print("Pooled block RMSE over signal tasks (same sources reused)")
    for v in views:
        err=np.stack([table[t,v] for t in tasks if t not in ("noise","shuffled")])
        print(v,round(float(np.sqrt(err.mean())),5))
    for strategy in ("simple","group_policy","policy"):
        for grp in ("signal","control"):
            part=[r for r in decisions if r["policy"]==strategy and
                  (r["task"] in ("noise","shuffled"))==(grp=="control")]
            kept=[r for r in part if r["accepted"]=="True"]
            changes=np.array([table[r["task"],"baseline"][SEEDS.index(int(r["seed"]))]-
                               table[r["task"],strategy][SEEDS.index(int(r["seed"]))] for r in kept])
            print(strategy,grp,"promotions",len(kept),"/",len(part),"improved",int(np.sum(changes>0)),
                  "worse",int(np.sum(changes<0)),dict(Counter(r["selected"] for r in kept)))
    for left,right in (("simple","baseline"),("group_policy","simple"),("policy","group_policy")):
        d=np.stack([table[t,right]-table[t,left] for t in tasks if t not in ("noise","shuffled")])
        print(left,"vs",right,"W/T/L",int((d>1e-12).sum()),int((abs(d)<=1e-12).sum()),
              int((d< -1e-12).sum()),"seeds with lower mean MSE",int((d.mean(axis=0)>0).sum()))
    print("Local event blocks, RMSE")
    print([(s["view"],round(s["rare_rmse"],4)) for s in summaries if s["task"]=="local"
           and s["view"] in ("baseline","simple","group_policy","policy")])
    print("Measurements outside unit error across synthetic signal tasks")
    print([(v,sum(s["outside"] for s in summaries if s["task"] not in ("noise","shuffled") and s["view"]==v))
           for v in ("baseline","simple","group_policy","policy")])
    clocks=[]
    for kind in ("all","fit"):
        for v in sorted({r["view"] for r in timing if (r["task"]=="all")==(kind=="all")}):
            ms=[int(r["ns"])/1e6 for r in timing if r["view"]==v and (r["task"]=="all")==(kind=="all")]
            clocks.append(dict(stage=kind,view=v,median_ms=float(np.median(ms)),calls=len(ms)))
    save(out/"costs.tsv",clocks)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
