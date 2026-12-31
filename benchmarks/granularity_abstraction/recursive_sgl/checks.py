"""Secondary audits. Keep the original transfer ranking frozen."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from pilot import write, dump
import sgl
import terrain
from context import GraphBatch


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def audits(path):
    rows = read(path/"held.tsv")
    ranking = read(path/"LEADERBOARD.tsv")
    plan = json.loads((path/"frozen.json").read_text())
    libs = {k:tuple(map(tuple,v)) for k,v in plan["menus"].items()}
    total = 128 * plan["cap"]
    ledger = []
    for entry in ranking:
        arm = entry["arm"]
        group = [r for r in rows if r["arm"] == arm and r["null"] == "0"]
        assert len(group) == len({r["graph_seed"] for r in group}) == 128
        chosen = [r for r in group if r["status"] == "accepted"]
        # The search stops on first fit or veto. Reducing the budget cannot
        # produce a new fit. A fit survives iff its complete work still fits.
        paid = int(entry["setup"])
        quota = (total-paid)//len(group)
        feasible = quota >= 0
        fits = [r for r in chosen if int(r["work"]) <= quota]
        ok = [r for r in fits if int(r["success"])]
        wins = [r for r in chosen if int(r["success"])]
        assert len(wins) == int(entry["solved"])
        ledger.append(dict(arm=arm, setup=paid, all_in_limit=total,
            new_limit=quota if feasible else "", new_solved=len(ok) if feasible else "",
            new_wrong=len(fits)-len(ok) if feasible else "",
            original_solved_by_seed=",".join(str(sum(int(r["seed"])==s for r in wins))
                                             for s in plan["seeds"]),
            original_worst=max(float(r["worst"]) for r in chosen),
            original_cat=sum(int(r["catastrophic"]) for r in chosen),
            calls_in_solutions=sum(r["script"].index(":") for r in wins),
            body_atoms_in_solutions=sum(len(r["expanded"]) for r in wins),
            original_rejections=sum(int(r["rollbacks"]) for r in group)))
    write(path/"shared_budget.tsv",ledger)
    # Re-execute reduced budgets against identical data. Inspect a larger
    # budget on the shifted family only to locate the failure, no retuning.
    prior = sgl.train_prior(plan["source_solutions"])
    menus = {a:sgl.Menu(libs[a],prior if a in {"atom_prior","nested_prior"} else None)
             for a in ("stop","pair","nested","repair","decoy","atom_prior","nested_prior")}
    menus["flat_replay"] = sgl.Menu(replay=menus["nested"].order)
    limits = {r["arm"]: r["new_limit"] for r in ledger}
    records = {(r["arm"], r["graph_seed"]):r for r in rows if r["null"]=="0"}
    more = []
    ncheck = 0
    for row in rows:
        if row["arm"] != "atoms" or row["null"]=="1":
            continue
        p = terrain.task(int(row["graph_seed"]), row["word"], bool(int(row["loop"])))
        tr, va = sgl.pack(*p.train), sgl.pack(*p.confirm)
        for arm,limit in limits.items():
            if limit == "":
                continue
            old = records[arm,row["graph_seed"]]
            lib = libs["nested"] if arm=="post" else None
            ans = sgl.solve(menus[old["action"]],tr,va,None,limit,rewrite=lib)
            keep = int(old["work"]) <= limit and old["status"]=="accepted"
            assert bool(ans.script)==keep and ans.work<=limit
            if keep:
                assert ans.script==old["script"] and str(ans.repeat)==old["repeat"]
            ncheck += 1
        if row["group"]=="shift":
            for arm in ("stop","pair","nested","atom_prior"):
                m = menus[arm]
                a = sgl.solve(m,tr,va,None,100000)
                worst,success,cat = "",0,""
                if a.script:
                    pred = sgl.evaluate(a.script,a.repeat,m.lib,GraphBatch.from_instances(p.test[0]))
                    e = abs(pred-p.test[1])
                    worst = float(max(e))
                    success = int(worst<1.e-8)
                    cat = int((e>2).sum())
                more.append(dict(key=row["graph_seed"],arm=arm,**vars(a),success=success,
                                 worst=worst,cat=cat))
    write(path/"shift_probe.tsv",more)
    # Mixed-size execution compared with separate graphs and the set oracle.
    rng = np.random.default_rng(94401)
    graphs = [terrain.sample(rng,large) for large in (False,True,False)]
    batch = GraphBatch.from_instances(graphs)
    one = GraphBatch.from_instances(graphs[:1])
    packed = sgl.pack(graphs)
    lib = libs["nested"]
    checks = 0
    for script,rep in menus["nested"].programs:
        w = sgl.unpack(script, lib)
        pred = sgl.evaluate(script,rep,lib,batch)
        expected = [terrain.truth(g,w,rep) for g in graphs]
        single = sgl.evaluate(script,rep,lib,one)
        native,_ = sgl.predict(packed,w,rep)
        np.testing.assert_allclose(pred,expected,rtol=0,atol=1.e-8)
        np.testing.assert_allclose(native,pred,rtol=0,atol=1.e-8)
        np.testing.assert_allclose(single,pred[:1],rtol=0,atol=1.e-8)
        checks += 1
    dump(path/"checks.json",dict(budget_replays=ncheck, programs_checked=checks,
            graphs_per_program=len(graphs),seed=94401,
            shifted_100k={a:sum(r["success"] for r in more if r["arm"]==a)
                          for a in sorted({r["arm"] for r in more})}))


if __name__ == "__main__":
    audits(Path(sys.argv[1]))
