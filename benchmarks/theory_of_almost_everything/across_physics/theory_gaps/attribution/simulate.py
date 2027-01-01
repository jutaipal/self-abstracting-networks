"""Independent finite test generator. Reads only the frozen plans.
Sufficient statistics for paired disagreements are sampled exactly as
binomials using conditional means computed from the test map.
"""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from san.hasa.urhasa.experiment import Probe, ExperimentalUrHASA

N, SMALL = 65536, 32
SEEDS = range(28001,28009)
CLASSES = ("constant","A","B","joint","fresh","detector")


def maps(rng):
    for kind in CLASSES:
        for k in range(12):
            a,b,c = np.indices((4,4,4))
            a,b,c = [rng.permutation(4)[x] for x in (a,b,c)]
            base = np.zeros(a.shape, dtype=bool)
            if kind == "A":
                z = a < (1+k%3)
            elif kind == "B":
                z = b < (1+k%3)
            elif kind == "joint":
                if k < 4:
                    z = ((a+b)%2 == 0)
                elif k < 8:
                    z = (a==0) & (b==0)
                else:
                    z = rng.integers(2,size=(4,4))[a,b].astype(bool)
                    z[a==0] = b[a==0] == 0
                    z[b==0] = a[b==0] == 0
            elif kind == "fresh":
                if k < 4:
                    z = (c < 2)
                elif k < 8:
                    z = (a==0) & (b==0) & (c==0)
                else:
                    z = rng.integers(2,size=(4,4,4)).astype(bool)
                    z[0,0,:] = [False,True,True,False]
            else:
                z = base
            z = z ^ bool(rng.integers(2))
            # Guard against degenerate generated functions.
            assert (np.any(z[:,:,1:] != z[:,:,:1]) == (kind=="fresh"))
            if kind != "fresh":
                assert (np.any(z[1:] != z[:1]) == (kind in ("A","joint")))
                assert (np.any(z[:,1:] != z[:,:1]) == (kind in ("B","joint")))
            yield kind,k,z


def probability(z, detector, word, error, failed=False):
    if detector:
        return .5
    if "tap" in word:
        clean = 0.
    else:
        current = "A"
        held = set()
        for op in word:
            if op == "turn":
                current = "B" if current == "A" else "A"
            elif op == "pin":
                if not failed:
                    held.add(current)
            else:
                raise ValueError(op)
        # A repeated coordinate is shared. Everything else is drawn independently.
        redraw = tuple(i for i,key in enumerate(("A","B","C")) if key not in held)
        p = z.mean(axis=redraw)
        clean = float((2*p*(1-p)).mean())
    flip = 2*error*(1-error)
    return clean*(1-flip)+(1-clean)*flip


def read_plan(path):
    raw = path.read_bytes()
    spec = json.loads(raw)["complete"]
    labels = [row[0] for row in spec["rows"]]
    probes = []
    for i,word in enumerate(spec["probes"]):
        lo,hi = np.array([row[1][i] for row in spec["rows"]]).T
        probes.append(Probe(tuple(word),"disagree",lo,hi))
    return spec,labels,probes,hashlib.sha256(raw).hexdigest()


def run():
    spec,labels,probes,digest = read_plan(Path("plans.json"))
    chosen = spec["plan"]["indices"]
    passive = [next(i for i,p in enumerate(probes) if not p.word)]
    no_tap = [i for i in chosen if "tap" not in probes[i].word]

    def call(ix,y,n):
        keep = ExperimentalUrHASA.compatible(labels,[probes[i] for i in ix],
                                             [y[i]/n for i in ix],radius=spec["radius"])
        return "+".join(keep) or "reject"

    rows = []
    for seed in SEEDS:
        gen,obs,base,perm,fail = [np.random.default_rng(s)
                                  for s in np.random.SeedSequence(seed).spawn(5)]
        block = []
        for kind,k,z in maps(gen):
            err = float(gen.uniform(0,1/512)) if k else 1/512
            arg = (z,kind=="detector")
            rates = np.array([probability(*arg,p.word,err) for p in probes])
            damaged = np.array([probability(*arg,p.word,err,True) for p in probes])
            short = obs.binomial(SMALL,rates)
            counts = short + obs.binomial(N-SMALL,rates)
            broken = fail.binomial(N,damaged)
            rand = sorted(base.choice(len(probes),size=len(chosen),replace=False).tolist())
            table = np.packbits(z).tobytes().hex()
            block.append(dict(seed=seed,truth=kind,index=k,bits=table,error=err,
                rates=rates.tolist(),n32=short.tolist(),counts=counts.tolist(),
                failure_counts=broken.tolist(),random_ix=rand,
                complete=call(chosen,counts,N),small=call(chosen,short,SMALL),
                passive=call(passive,counts,N),random=call(rand,counts,N),
                no_tap=call(no_tap,counts,N),broken=call(chosen,broken,N),
                max_error=float(max(abs(counts[i]/N-rates[i]) for i in chosen))))
        # Reassign complete records, preserving correlation across all controls.
        for rec,other in zip(block,perm.permutation(len(block))):
            rec["permuted"] = block[other]["complete"]
        rows.extend(block)

    def summarize(records,key):
        out = Counter(dict(correct=0,wrong=0,ambiguous=0,reject=0))
        for row in records:
            v = row[key]
            state = ("correct" if v==row["truth"] else "reject" if v=="reject" else
                     "ambiguous" if "+" in v else "wrong")
            out[state] += 1
        return dict(out)

    def subset(kind):
        return [r for r in rows if r["truth"]==kind]

    result = dict(plan_sha256=digest,seeds=list(SEEDS),pairs=N,small_pairs=SMALL,
                  tests=spec["probes"],chosen=chosen,
                  within_target=sum(r["max_error"]<=spec["radius"] for r in rows),
                  max_error=max(r["max_error"] for r in rows))
    for key in ("complete","passive","no_tap","small","random","permuted","broken"):
        result[key] = dict(all=summarize(rows,key),
                           by_class={k:summarize(subset(k),key) for k in CLASSES})
    # The very same fresh bit could be drawn by component A after its checkpoint,
    # then passed through the deterministic identity. Its data law is unchanged.
    twins = [r for r in subset("fresh") if r["index"]<4]
    result["late_A_recoded"] = dict(records=len(twins),
                                     called_fresh=sum(r["complete"]=="fresh" for r in twins))
    with open("trials.csv","w",newline="") as fp:
        writer = csv.DictWriter(fp,rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    Path("summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["max_error"],result["within_target"],result["late_A_recoded"])
    for k,v in result.items():
        if isinstance(v,dict) and "all" in v:
            print(k,v["all"])


if __name__=="__main__":
    run()
