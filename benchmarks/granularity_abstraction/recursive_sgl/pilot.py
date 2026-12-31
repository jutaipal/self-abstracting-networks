"""Frozen paired runs. Separate task IDs and evaluators from the search arguments."""
import argparse
import csv
import json
from pathlib import Path
import resource
from time import process_time_ns as clock
import numpy as np

import sgl
import terrain
from context import director_types, GraphBatch

CAP = sgl.CAP
ACTIONS = ("stop", "pair", "nested", "repair")  # stop editing the alphabet = atoms
DIAG = 16 * 8  # nominal charge, seed subtraction, squared norm, 3 masks + 3 sums
SEED = 91200


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False,
                               default=lambda x: x.item())+"\n")


def write(path, rows):
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def diagnostics(train):
    gs, y = train
    weights = np.stack([g.node_feats[:,0] for g in gs])
    states = np.stack([g.node_states for g in gs])
    residual = y - weights[np.arange(len(gs)), [g.seed for g in gs]]
    sums = np.stack([(weights*(states == k)).sum(axis=1) for k in (1,2,3)])
    align = (sums @ residual) / (np.linalg.norm(sums, axis=1)*np.linalg.norm(residual)+1.e-12)
    return np.array([residual @ residual / (np.sum(weights**2)+1.e-12),
                     np.mean(np.abs(residual)<1.e-8), np.max(align), 0.])


def setup(path):
    d = director_types()
    time, cost, menus = {}, {}, {}
    diary = []
    def build(name, *args, **kwargs):
        t = clock()
        menus[name] = sgl.Menu(*args, **kwargs)
        time[name] = clock()-t
        cost[name] = 0
    build("stop")
    def experiment(stage, seed, w, repeat, arms, cap):
        p = terrain.task(seed, w, repeat)
        t = clock()
        tr = sgl.pack(*p.train)
        va = sgl.pack(*p.confirm)
        te = sgl.pack(p.test[0])
        record = dict(stage=stage, seed=seed, target=w, repeat=int(repeat), arms={})
        units = 0
        for arm in arms:
            m = menus[arm]
            ans = sgl.solve(m, tr, va, None, cap)
            body, solved, audit = "", False, 0
            if ans.script:
                body = sgl.unpack(ans.script, m.lib)
                pred, audit = sgl.predict(te, body, ans.repeat)
                solved = bool(np.max(abs(pred-p.test[1])) < 1.e-8)
            record["arms"][arm] = dict(body=body, mode=int(ans.repeat),
                        success=solved, search=ans.work, audit=audit, trials=ans.trials,
                        utility=float(solved) - .5*ans.work/cap)
            units += ans.work + audit
        diary.append(record)
        return p, record, clock()-t, units

    found = []
    cost["source"] = time["source"] = 0
    for j, w in enumerate(terrain.SOURCE):
        _, rec, t, units = experiment("source", SEED+j, w, False, ["stop"], CAP)
        time["source"] += t
        cost["source"] += units
        r = rec["arms"]["stop"]
        if r["success"]:
            found.append(r["body"])
    t = clock()
    l1 = sgl.induce(found)
    time["mine1"] = clock()-t
    t = clock()
    l2 = sgl.induce(found, l1)
    time["mine2"] = clock()-t
    build("pair", l1)
    build("nested", l2)
    assert len(l1) == 1 and len(l2) == 2
    # Revised alphabet mined only from flat solutions where the current library
    # lost to the same-budget flat search. No target strings are passed to induce.
    repairs, meta, held = terrain.manifest()
    salvage = []
    cost["salvage"] = time["salvage"] = 0
    for j, (_, w) in enumerate(repairs):
        _, rec, t, units = experiment("repair", SEED+100+j, w, j%2 == 0,
                                      ["stop","nested"], CAP)
        cost["salvage"] += units
        time["salvage"] += t
        a,b = rec["arms"].values()
        if a["success"] and a["utility"] > b["utility"]:
            salvage.append(a["body"])
    t = clock()
    alternative = sgl.induce(salvage)
    time["remine"] = clock()-t
    build("repair", alternative)
    t = clock()
    prior = sgl.train_prior(found)
    time["prior"] = clock()-t
    build("atom_prior", (), prior)
    build("nested_prior", l2, prior)
    build("decoy", (("n","n"), ("0","0")))
    build("flat_replay", (), replay=menus["nested"].order)
    assert menus["flat_replay"].raw == menus["nested"].raw
    # Counterfactual value of editing the grammar relative to retaining atoms.
    director = d.SelfAbstractingDirector(action_space=ACTIONS, max_terms_per_rule=3,
                                        seed=SEED)
    cost["meta"] = time["meta"] = 0
    for j, (_, w) in enumerate(meta):
        for k in range(2):
            p, rec, t, units = experiment("meta", SEED+200+2*j+k, w, bool(k), ACTIONS, CAP-DIAG)
            now = clock()
            r = rec["arms"]
            gains = {a: r[a]["utility"]-r["stop"]["utility"] for a in ACTIONS}
            vec = diagnostics(p.train)
            rec["D"] = vec.tolist()
            director.log_experience(d.MissionExperience(str(len(diary)), vec, "stop", 0., 0.,
                                                        counterfactual_gains=gains))
            cost["meta"] += units + DIAG
            time["meta"] += t + clock()-now
    t = clock()
    director.fit_and_self_abstract(n_adversarial_rounds=2)
    director.freeze()
    means = {a: np.mean([r["arms"][a]["utility"] for r in diary if r["stage"]=="meta"])
             for a in ACTIONS}
    constant = max(means, key=means.get)
    time["director_fit"] = clock()-t
    for m in menus.values():
        assert set(m.order) == set(menus["stop"].order)
    # Setup is stand-alone per arm. A learned method needs a source solver.
    src = ["stop","source"]
    mine = src+["mine1","mine2"]
    base = mine+["nested"]
    portfolio = base+["pair","salvage","remine","repair","meta","director_fit"]
    dependency = dict(atoms=["stop"], post=mine, pair=src+["mine1","pair"],
            nested=base, repair=base+["salvage","remine","repair"],
            atom_prior=src+["prior","atom_prior"], nested_prior=mine+["prior","nested_prior"],
            flat_replay=base+["flat_replay"], decoy=["decoy"],
            constant=portfolio, director=portfolio, double=["stop"])
    upfront = {a: sum(cost.get(k,0) for k in stages) for a, stages in dependency.items()}
    plan = dict(seeds=terrain.SEEDS, cap=CAP, query_limit=0, test_words=held,
                menus={a:m.lib for a,m in menus.items()}, old_seed=terrain.OLD_SEED,
                source_solutions=found, recovered=salvage, controller=director.summary_dict(),
                meta_mean=means, constant=constant, costs=cost, upfront=upfront, stages=dependency)
    dump(path/"learning.json", diary)
    dump(path/"frozen.json", plan)
    return menus, director, plan, time


def search(arm, train, tr, va, menus, director, const):
    paid = 0
    mode = {"atoms":"stop","double":"stop","post":"stop","constant":const}.get(arm,arm)
    if arm == "director":
        mode, _ = director.choose_action(diagnostics(train))
        paid = DIAG
    rewrite = menus["nested"].lib if arm=="post" else None
    m = menus[mode]
    ans = sgl.solve(m,tr,va,None,(2 if arm=="double" else 1)*CAP-paid,rewrite=rewrite)
    ans.work += paid
    return mode, ans, m.lib if rewrite is None else rewrite


def heldout(path, menus, director, plan, times):
    arms = list(plan["upfront"])
    records, cpu = [], {a:0 for a in arms}
    for seed in terrain.SEEDS:
        for i,(family,w) in enumerate(plan["test_words"]):
            repeat = (i + terrain.SEEDS.index(seed)) % 2 == 1
            for null in ([False,True] if i%4==0 else [False]):
                key = seed*100+i
                p = terrain.task(key,w,repeat,null)
                t = clock()
                train = sgl.pack(*p.train)
                confirm = sgl.pack(*p.confirm)
                packed = clock()-t
                te = sgl.pack(p.test[0])
                batch = GraphBatch.from_instances(p.test[0])
                row = {}
                # Rotate arm order. Identical graph/label splits and search limits.
                for arm in np.random.default_rng(key).permutation(arms).tolist():
                    start = clock()
                    mode, a, lib = search(arm,p.train,train,confirm,menus,director,plan["constant"])
                    elapsed = clock()-start
                    if not null:
                        cpu[arm] += elapsed+packed
                    body = ""
                    loss = worst = cat = ""
                    success = exact = inference = 0
                    if a.script:
                        body = sgl.unpack(a.script,lib)
                        pred, inference = sgl.predict(te,body,a.repeat)
                        sanity = sgl.evaluate(a.script,a.repeat,lib,batch)
                        np.testing.assert_allclose(pred,sanity,rtol=0,atol=1.e-8)
                        errors = np.abs(pred-p.test[1])
                        worst = float(errors.max())
                        loss = float(np.sqrt(np.mean(errors**2)))
                        cat = int((errors > 2.).sum())
                        success = int(worst < 1.e-8)
                        exact = int(body==w and a.repeat==repeat)
                    row[arm] = dict(seed=seed, graph_seed=key, group=family, null=int(null),
                                  word=w, loop=int(repeat), arm=arm, action=mode, **vars(a),
                                  expanded=body, exact=exact, success=success, rmse=loss, worst=worst,
                                  catastrophic=cat, inference=inference)
                for check, other in [("post","atoms"),("flat_replay","nested")]:
                    for field in ("work","expanded","repeat","trials","success","rmse"):
                        assert row[check][field] == row[other][field]
                records.extend(row[a] for a in arms)
    write(path/"held.tsv",records)
    setup_cpu = {a: sum(times[k] for k in stages) for a,stages in plan["stages"].items()}
    dump(path/"cpu.json",dict(build_ns=times, setup_ns=setup_cpu, online_ns=cpu,
                              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    summary=[]
    for arm in arms:
        selected = [r for r in records if r["arm"]==arm]
        ids = [r for r in selected if not r["null"]]
        ok = sum(r["success"] for r in ids)
        used = sum(r["work"] for r in ids)
        start = plan["upfront"][arm]
        summary.append(dict(arm=arm,n=len(ids),solved=ok,exact=sum(r["exact"] for r in ids),
            wrong=sum(r["status"]=="accepted" and not r["success"] for r in ids),
            null_accepted=sum(r["null"] and r["status"]=="accepted" for r in selected),
            setup=start,online=used,total=start+used,per_solution=round((start+used)/ok,1) if ok else "",
            **{f:sum(r["success"] for r in ids if r["group"]==f)
               for f in ("triple","quad","gap","shift")}))
    write(path/"LEADERBOARD.tsv",summary)
    print((path/"LEADERBOARD.tsv").read_text())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--freeze-only",action="store_true")
    args = parser.parse_args()
    args.path.mkdir(exist_ok=True)
    frozen = setup(args.path)
    if not args.freeze_only:
        heldout(args.path,*frozen)
