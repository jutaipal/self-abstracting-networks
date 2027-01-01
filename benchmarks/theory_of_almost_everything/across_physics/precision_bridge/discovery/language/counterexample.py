"""A last independent challenge for singletons, always attempted before testing."""
from collections import defaultdict
import csv
import json
import numpy as np
from followup import LEVELS
from measure import frozen, save, RevisionSession, describe, OUT
from terrain import truth, fresh, archived, effective, RADIUS, EPS
from worlds import worlds


def main():
    lang = frozen()
    result = []
    events = []

    def run(token, model, box, point, ids, kind, k, index, op, loc, cohort):
        number,family,_ = token.split("_")
        seed = int(number)*100+index
        b = float(effective(np.array([point]),ids,op)[0])
        fn = truth(family,ids,op,loc,kind,k/8,b)
        s = RevisionSession(model,box,language=lang,seed=seed,budget=512)
        s.record(point,float(fn(point)[0]),RADIUS)
        idx = len(result)
        for j in range(6):
            q = s.propose_ladder(LEVELS)
            if q is None:
                break
            y = float(fn(q.settings)[0])
            s.record(q.settings,y,q.radius)
            events.append(dict(id=idx,step=j+1,settings=json.dumps(q.settings,separators=(",",":")),
                               reading=y,radius=q.radius,status=s.status))
        before = describe(s)
        rec = dict(id=idx,cohort=cohort,panel=token,kind=kind,op=op,location=loc,k=k,seed=seed,
                   initial=s.history[0][1],tests=len(s.history)-1,solution=before,
                   radius=LEVELS[-1],score="",proposal="",prediction="",reading="",
                   random="",random_prediction="",random_reading="",max_error="",
                   was_wrong=0,random_reject=0,designed_reject=0)
        if s.solution:
            h = s.solution
            q = s.propose_counterexample(LEVELS[-1])
            assert q is not None
            alt = np.random.default_rng(seed+3000000).uniform(*box.T)
            v,w = s.predictions([q.settings,alt])[:,0]
            y,z = fn([q.settings,alt])
            s.record(q.settings,y,q.radius)
            # Score after choosing both queries.
            test = np.random.default_rng(seed+2000000).uniform(*box.T,size=(256,9))
            err = float(max(abs(s.predictions(test,[h])[:,0]-fn(test))))
            rec.update(score=q.score,proposal=json.dumps(q.settings,separators=(",",":")),
                     prediction=v,reading=y,random=json.dumps(alt.tolist(),separators=(",",":")),
                     random_prediction=w,random_reading=z,max_error=err,was_wrong=int(err>EPS),
                     random_reject=int(abs(w-z)>q.radius),designed_reject=int(s.solution is None))
        result.append(rec)

    for token,model,box,first,ids in archived():
        for j,(op,loc) in enumerate(worlds(ids)):
            for kind,k in (("curved",-4),("adversarial",0),("plain",0)):
                run(token,model,box,first,ids,kind,k,j,op,loc,"replay")
    for seed in [*range(74601,74609),*range(74701,74709)]:
        for family in ("phase","square"):
            for count in (1,2):
                token = f"{seed}_{family}_{count}"
                model,box,point,ids = fresh(seed,family,count)
                for j,(op,loc) in enumerate(worlds(ids)):
                    if seed<74700:
                        for kind,k in (("nested",(-5,-3,3,5)[(seed+j)%4]),("unseen",0)):
                            run(token,model,box,point,ids,kind,k,j,op,loc,"replay")
                    else:
                        for kind,k in (("curved",-4),("adversarial",0)):
                            run(token,model,box,point,ids,kind,k,j,op,loc,"fresh")
    # Compare against previous trajectories only after finishing all designs.
    def key(r):
        return (r["panel"],r["op"],r["location"],r["kind"])
    with open(OUT/"adaptive.tsv") as f:
        prior = {key(r):r for r in csv.DictReader(f,delimiter="\t") if r["policy"]=="adaptive"}
    groups = defaultdict(list)
    for r in result:
        if r["cohort"]=="replay":
            old = prior.pop(key(r))
            assert r["solution"]==old["solution"] and r["tests"]==int(old["tests"])
        groups[r["cohort"],r["kind"]].append(r)
    assert not prior
    save("counterexample.tsv",result)
    save("counterexample_trials.tsv.gz",events)
    output = []
    for (cohort,kind),rr in groups.items():
        accepted = [r for r in rr if r["solution"]]
        bad = [r for r in accepted if r["was_wrong"]]
        output.append(dict(cohort=cohort,kind=kind,n=len(rr),challenged=len(accepted),wrong=len(bad),
            random_still_wrong=sum(1-r["random_reject"] for r in bad),
            designed_still_wrong=sum(1-r["designed_reject"] for r in bad),
            lost_correct=sum(r["designed_reject"] for r in accepted if not r["was_wrong"])))
    save("counterexample_summary.tsv",output)


if __name__=="__main__":
    main()
