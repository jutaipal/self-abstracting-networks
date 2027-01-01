"""Post-primary precision selection. See FOLLOWUP.md for the frozen policy."""
from collections import defaultdict
from fractions import Fraction as Q
import csv
import json
import numpy as np
from measure import save, frozen, describe, execute, RevisionSession, OUT
from terrain import archived, fresh, truth, effective, EPS, RADIUS
from worlds import worlds

LEVELS = [RADIUS/(2**j) for j in range(6)]


def certificate():
    # The gate difference in magnitude is |d| with u=t(1-t) and
    # d=u(1-2t-u/4)/16. See README for the derivative bound.
    def d(t):
        u = t*(1-t)
        return u*(1-2*t-u/4)/16
    grid = 1024
    upper = max(abs(d(Q(i,grid))) for i in range(grid+1))+Q(13,128)/(2*grid)
    assert upper*Q(37,10)<Q(242,10000)
    return upper


def main():
    assert __debug__
    upper = certificate()
    print("Certified maximum output discrepancy for phase and square-after:",
          float(upper*Q(37,10)))
    lang = frozen()
    with open(OUT/"scores.tsv") as f:
        replay = {(r["panel"],r["op"],r["location"]):r for r in csv.DictReader(f,delimiter="\t")
                  if r["kind"]=="curved" and r["policy"]=="learned" and r["original"]!=""}
    assert len(replay)==20
    scores,events = [],[]

    def run(token, model, box, point, ids, kind, k, index, op, loc, policy):
        number,family,_ = token.split("_")
        seed = int(number)*100+index
        anchor = float(effective(np.array([point]),ids,op)[0])
        fn = truth(family,ids,op,loc,kind,k/8,anchor)
        reading = float(fn(point)[0])
        key = (token,op,loc)
        prior = kind=="curved" and key in replay
        if prior:
            assert abs(reading-float(replay[key]["initial"]))<1e-13
            reading = float(replay[key]["initial"])
        bound,previous = "", ""
        if policy=="resume":
            s,_,_,trace = execute(model,box,point,reading,fn,lang,"learned",seed)
            previous = replay[key]["id"]
            assert len(trace)==int(replay[key]["tests"])==6 and s.status=="ambiguous"
            assert {(h.rival,h.gate.op,h.gate.k,h.gate.depth) for h in s.pool}=={
                (index,"square",-4,1),(index,"square",-2,2)}
            assert (family=="phase" or (family=="square" and loc=="after"))
            bound = float(upper*(Q(37,10) if family=="phase" else Q(64,25)))
        else:
            s = RevisionSession(model,box,language=lang,seed=seed,budget=512)
            s.record(point,reading,RADIUS)
        old = np.flatnonzero(abs(model.predict_all([point])[0]-reading)<=RADIUS)
        assert len(old)<=1
        idx = len(scores)
        # An experimental fault shared over all queries and kinds for this seed.
        roles = np.random.default_rng(int(number)).permutation(8)
        perm = np.arange(9)
        perm[1+roles[:4]] = 1+roles[[2,3,0,1]]
        rng = np.random.default_rng(seed+900000)
        used, rejected = [], False
        for j in range(2 if policy=="resume" else 6):
            q = s.propose_ladder(LEVELS)
            if q is None:
                break
            u = np.array(q.settings)
            y = float(fn(u[perm] if policy=="rewired" else u)[0])
            e = q.radius
            measurement = y+float(rng.uniform(-e,e)) if policy=="noise" else y
            before = len(s.pool)
            prediction = float(model.predict_all([u])[0,old[0]]) if len(old) else None
            rejected |= prediction is not None and abs(prediction-measurement)>e
            status = s.record(u,measurement,e)
            if q.guaranteed_split:
                assert len(s.pool)<before
            used.append(e)
            events.append(dict(id=idx,step=j+1,kind=q.kind,candidates=before,score=q.score,
                          guaranteed=int(q.guaranteed_split),settings=json.dumps(q.settings,separators=(",",":")),
                          prior=prediction,signal=y,reading=measurement,radius=e,remaining=len(s.pool),status=status))
        test = np.random.default_rng(seed+2000000).uniform(*box.T,size=(256,9))
        err = ""
        if s.solution:
            err = float(np.max(abs(s.predictions(test)[:,0]-fn(test))))
        scores.append(dict(id=idx,panel=token,kind=kind,op=op,location=loc,k=k,policy=policy,
                     seed=seed,initial=reading,prior20=int(prior),previous_id=previous,
                     alias_upper=bound,rejected=int(rejected),status=s.status,solution=describe(s),
                     tests=len(used),radii=json.dumps(used,separators=(",",":")),remaining=len(s.pool),
                     max_error=err,resolved=int(err!="" and err<=EPS),false_accept=int(err!="" and err>EPS)))

    for token,model,box,point,ids in archived():
        for j,(op,loc) in enumerate(worlds(ids)):
            for kind,k in (("curved",-4),("adversarial",0),("plain",0)):
                policies = ["adaptive"]
                if kind=="curved":
                    policies += ["noise","rewired"]
                    if replay.get((token,op,loc),{}).get("status")=="ambiguous":
                        policies.append("resume")
                for policy in policies:
                    run(token,model,box,point,ids,kind,k,j,op,loc,policy)
    for seed in range(74601,74609):
        for family in ("phase","square"):
            for count in (1,2):
                token = f"{seed}_{family}_{count}"
                model,box,point,ids = fresh(seed,family,count)
                for j,(op,loc) in enumerate(worlds(ids)):
                    for kind,k in (("nested",(-5,-3,3,5)[(seed+j)%4]),("unseen",0)):
                        run(token,model,box,point,ids,kind,k,j,op,loc,"adaptive")

    assert sum(r["policy"]=="resume" for r in scores)==18
    save("adaptive.tsv",scores)
    save("adaptive_trials.tsv.gz",events)
    groups = defaultdict(list)
    for r in scores:
        groups[r["kind"],r["policy"]].append(r)
        if r["prior20"] and r["policy"]!="resume":
            groups["prior20",r["policy"]].append(r)
    out = []
    for (case,p),rows in groups.items():
        out.append(dict(case=case,policy=p,n=len(rows),recovered=sum(t["resolved"] for t in rows),
                  wrong=sum(t["false_accept"] for t in rows),abstained=sum(t["status"]!="confirmed" for t in rows),
                  incompatible=sum(t["status"]=="incompatible" for t in rows),
                  mean_queries=float(np.mean([t["tests"] for t in rows])),
                  max_queries=max(t["tests"] for t in rows)))
    save("adaptive_summary.tsv",out)


if __name__=="__main__":
    main()
