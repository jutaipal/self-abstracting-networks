"""Measure recovery, not just rejection, for every original world and fresh cases."""
from collections import defaultdict
import numpy as np
from measure import execute, describe, frozen, save
from terrain import archived, effective, fresh, read, truth, EPS, RADIUS
from worlds import worlds

POLICIES = ("old","flat","learned","full","random","noise","precision")


def run():
    lang = frozen()
    history,summary = [],[]
    baseline = {(r["id"],r["op"],r["gate"],r["case"]):r for r in read("stress.tsv")}
    assert sum(int(r["accepted"]) for k,r in baseline.items() if k[3]=="curved")==20

    def evaluate(token,model,box,first,ids,kind,op,loc,coef,index,policies):
        family = token.split("_")[1]
        anchor = float(effective(np.array([first]),ids,op)[0])
        oracle = truth(family,ids,op,loc,kind,coef,anchor)
        initial = float(oracle(first)[0])
        row = baseline.get((token,op,loc,kind))
        if row:
            assert abs(float(row["noiseless"])-initial)<1e-12
            initial = float(row["noiseless"])
        # Factor groups share design and test seeds, even across different truths.
        seed = int(token[:5])*100+index
        for policy in policies:
            mode = "learned" if policy in ("noise","precision") else policy
            s,old,falsified,events = execute(
                model,box,first,initial,oracle,lang,mode,seed,
                noise=policy=="noise",precision=policy=="precision")
            if row:
                assert (old is not None)==bool(int(row["accepted"]))
                if old is not None:
                    assert int(row["selected"])==old
            # These post-decision draws never feed the learner.
            test = np.random.default_rng(seed+2000000).uniform(*box.T,size=(256,9))
            y = oracle(test)
            err = ""
            if s.solution is not None:
                err = float(np.max(abs(s.predictions(test)[:,0]-y)))
            base_error = (float(np.max(abs(model.predict_all(test)[:,old]-y)))
                          if old is not None else "")
            ident = len(summary)
            for r in events:
                import json
                history.append(dict(id=ident,**{**r,"settings":json.dumps(r["settings"],separators=(",",":"))}))
            first_fail = next((v["step"] for v in events if v["prior"] is not None and
                               abs(v["prior"]-v["reading"])>v["radius"]),0)
            summary.append(dict(id=ident,panel=token,kind=kind,op=op,location=loc,
                           k=round(coef*8),policy=policy,seed=seed,initial=initial,
                           original=old if old is not None else "",original_error=base_error,
                           previously_accepted=int(old is not None),first_rejection=first_fail,
                           status=s.status,solution=describe(s),tests=len(events),evaluations=s.evaluations,
                           initial_size=len(s.archive),remaining=len(s.pool),max_error=err,
                           resolved=int(err!="" and err<=EPS),false_accept=int(err!="" and err>EPS)))

    for token,model,box,first,ids in archived():
        for j,(op,loc) in enumerate(worlds(ids)):
            evaluate(token,model,box,first,ids,"curved",op,loc,-.5,j,POLICIES)
            evaluate(token,model,box,first,ids,"adversarial",op,loc,0.,j,["learned","precision"])
            evaluate(token,model,box,first,ids,"plain",op,loc,0.,j,["old","learned","noise"])
        print(token,"complete",flush=True)
    for seed in range(74601,74609):
        for family in ("phase","square"):
            for k in (1,2):
                token = f"{seed}_{family}_{k}"
                model,box,first,ids = fresh(seed,family,k)
                for j,(op,loc) in enumerate(worlds(ids)):
                    # Magnitudes 3/8 and 5/8 and depth two absent from calibration.
                    a = (-.625,-.375,.375,.625)[(seed+j)%4]
                    evaluate(token,model,box,first,ids,"nested",op,loc,a,j,POLICIES)
                    evaluate(token,model,box,first,ids,"unseen",op,loc,0.,j,["learned","precision"])
        print(seed,"transfer complete",flush=True)
    save("scores.tsv",summary)
    save("trials.tsv.gz",history)
    grouped = defaultdict(list)
    for r in summary:
        grouped[r["kind"],r["policy"]].append(r)
        if r["kind"]=="curved" and r["previously_accepted"]:
            grouped["prior20",r["policy"]].append(r)
    result = []
    for (k,p),rows in grouped.items():
        result.append(dict(case=k,policy=p,n=len(rows),rejected_prior=sum(t["first_rejection"]>0 for t in rows),
                    recovered=sum(t["resolved"] for t in rows),wrong=sum(t["false_accept"] for t in rows),
                    abstained=sum(t["status"]!="confirmed" for t in rows),
                    incompatible=sum(t["status"]=="incompatible" for t in rows),
                    mean_queries=float(np.mean([t["tests"] for t in rows])),
                    mean_evals=float(np.mean([t["evaluations"] for t in rows]))))
    save("summary.tsv",result)


if __name__=="__main__":
    run()
