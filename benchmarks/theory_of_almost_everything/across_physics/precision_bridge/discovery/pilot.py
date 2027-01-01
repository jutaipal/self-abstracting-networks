"""Freeze a proposed experiment and all predictions before revealing any oracle value."""
from dataclasses import asdict
from pathlib import Path
import csv
import gzip
import io
import json
import numpy as np
from san.hasa.contradiction import Panel
from san.hasa.math_graph_projector import UniversalMathGraphProjector
from worlds import FAMILIES, SEEDS, settings, worlds, observe

OUT = Path("out")
EPS = 1e-9
NOISE = .025
RADIUS = NOISE+EPS
BUDGET = 4096


def table(name, items):
    buf = io.StringIO()
    w = csv.DictWriter(buf,fieldnames=items[0],delimiter="\t",lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    data = buf.getvalue().encode()
    (OUT/name).write_bytes(gzip.compress(data,mtime=0) if name.endswith(".gz") else data)


def shuffled(p,rng):
    idx = np.argsort(p.x,kind="stable").reshape(-1,8)
    y = p.y.copy()
    y[idx] = p.y[rng.permuted(idx,axis=1)]
    return Panel(p.x,p.controls,y)


def design(projector, d,c,box,seed):
    # This boundary receives no family ID, true columns or candidate equations.
    report = projector.fit_contradictions(d,c,error=EPS)
    trial = report.design(box, radius=RADIUS, seed=seed, budget=BUDGET)
    return report, trial


def maxerr(a,b):
    return float(np.max(abs(a-b)))


def run():
    OUT.mkdir(exist_ok=True)
    panels, results, trials, null, hidden, raw, predictions = [], [], [], [], [], [], []
    solver = UniversalMathGraphProjector()
    for seed in SEEDS:
        for family in FAMILIES:
            for k in (1,2):
                token = f"{seed}_{family}_{k}"
                d,c,tied,box,ids,proxy,test = settings(seed,family,k)
                report,trial = design(solver,d,c,box,seed+10000)
                codes = [dict(control=asdict(r.control), node=r.node,
                              formula=r.expression) for r in report.rivals]
                guesses = {r.control.columns for r in report.rivals}
                # Freeze candidate list and reading point ahead of the first oracle call.
                trials.append(dict(id=token, bounds=box.tolist(),
                          status=report.status,codes=codes,
                          design=asdict(trial) if trial else None))
                (OUT/"designs.json").write_text(json.dumps(trials,indent=1,allow_nan=False)+"\n")
                for block,p in [("discovery",d),("confirm",c)]:
                    for x,z,y in zip(p.x,p.controls,p.y):
                        raw.append(dict(id=token,block=block,x=x,
                                   bits="".join(str(int(b)) for b in z),y=y))
                # Baselines see the same discovery inputs. The first rival uses
                # confirmation but no intervention. Random design probabilities
                # use an independent uniform panel, with the same setting budget.
                rand = np.random.default_rng(seed+20000).uniform(*box.T,size=(BUDGET,9))
                a = solver.fit_empirical(np.column_stack((d.x,d.controls)),d.y)
                naive = a.graph.eval_batch(test)
                if len(report.rivals)>1:
                    pred = report.predict_all(rand)
                    gaps = np.min(np.diff(np.sort(pred,axis=1),axis=1),axis=1)
                    robust = float(np.mean(gaps>2*RADIUS))
                    ep = rand.copy()
                    ep[:,1:] = np.rint(ep[:,1:])
                    gap = np.diff(np.sort(report.predict_all(ep),axis=1),axis=1)
                    end_gap = float(np.max(gap.min(axis=1)))
                else:
                    robust,end_gap = 0.,0.
                mask = np.delete(np.arange(8),ids)
                blind = solver.fit_contradictions(
                    Panel(d.x,d.controls[:,mask],d.y),
                    Panel(c.x,c.controls[:,mask],c.y), error=EPS)
                no_pair = solver.fit_contradictions(d,c,error=EPS,interactions=False)
                alias = solver.fit_contradictions(d,tied,error=EPS)
                calm = solver.fit_contradictions(Panel(d.x,d.controls,np.zeros_like(d.y)),
                                     Panel(c.x,c.controls,np.zeros_like(c.y)),error=EPS)
                panels.append(dict(id=token, seed=seed, family=family, controls=k,
                      true=",".join(map(str,ids)),proxy=proxy,conflicts=len(report.witnesses),
                      lower_bound=max([w.minimum_states for w in report.witnesses]+[1]),
                      candidates=report.controls_tried, fits=report.fits,
                      discovery=report.discovery_survivors, survivors=len(report.rivals),
                      recovered=int(guesses=={ids}),alias_sets=len({r.control.columns for r in alias.rivals}),
                      masked=blind.status, no_interaction=no_pair.status, calm=calm.status,
                      max_margin=trial.margin if trial else "",random_robust=robust,
                      endpoint_best_gap=end_gap,raw_projector=a.math_expression))
                # Equal outcomes in one group define latent states only up to
                # relabelling. Never use this oracle-assisted audit for prediction.
                hidden.append(dict(id=token,no_columns=solver.fit_contradictions(
                     Panel(d.x,d.controls[:,:0],d.y),Panel(c.x,c.controls[:,:0],c.y),
                     error=EPS).status,masked_survivors=len(blind.rivals),
                     alias_survivors=len(alias.rivals), no_pairs=len(no_pair.rivals)))
                shuf = np.random.default_rng(seed+30000)
                for i in range(19):
                    ctrl = solver.fit_contradictions(shuffled(d,shuf),shuffled(c,shuf),error=EPS)
                    null.append(dict(id=token,draw=i,witnesses=len(ctrl.witnesses),
                                     survivors=len(ctrl.rivals)))
                noise = np.random.default_rng(seed+40000)
                archive = report.predict_all(test) if report.rivals else np.empty((len(test),0))
                for world in worlds(ids):
                    # Observation and held-out data enter only after design.
                    truth = observe(family,ids,world,test)
                    found,reading,correct,err = (),None,False,None
                    if trial is not None:
                        value = float(observe(family,ids,world,np.array([trial.settings]))[0])
                        reading = value + noise.uniform(-NOISE,NOISE)
                        found = trial.compatible(reading)
                        if len(found)==1:
                            err = maxerr(archive[:,found[0]],truth)
                            correct = err<=EPS
                    results.append(dict(id=token,function=world[0],gate=world[1],
                                  reading=reading,compatible=len(found),
                                  chosen=found[0] if len(found)==1 else "",
                                  success=int(correct),test_max=err,
                                  first_max=maxerr(archive[:,0],truth) if archive.size else "",
                                  pooled_max=maxerr(naive,truth)))
                    pred = archive[:,found[0]] if len(found)==1 else [None]*len(test)
                    for i,r in enumerate(test):
                        predictions.append(dict(id=token,function=world[0],gate=world[1],i=i,
                                x=r[0],**{f"z{j}":v for j,v in enumerate(r[1:])},
                                target=truth[i],pred=pred[i],pooled=naive[i]))
                print(token,"rivals",len(codes),"correct sensor",guesses=={ids},
                      "margin",round(trial.margin,5) if trial else None,flush=True)
    for name,rows in [("panels.tsv",panels),("worlds.tsv",results),("ablation.tsv",hidden),
                      ("null.tsv",null),("endpoints.tsv.gz",raw),("test.tsv.gz",predictions)]:
        table(name,rows)


if __name__=="__main__":
    run()
