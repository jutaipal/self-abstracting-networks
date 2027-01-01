"""Aggregate the preserved predictions without running either SC or urHASA."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def summarize(root):
    fits=read(root/"frozen.json")
    raw=[r for p in sorted((root/"results").glob("*.jsonl")) for r in lines(p)]
    checksum=hashlib.sha256((root/"frozen.json").read_bytes()).hexdigest()
    independent=lines(root/"independent.jsonl")
    designs=read(root/"designs.json")
    transfer=read(root/"transfer.json")
    effects=read(root/"effects.json")
    executions=lines(root/"executed.jsonl")
    pairs=[(s,m) for s in range(91031,91043) for m in (0,1)]
    if any([(r["seed"],r["mirror"]) for r in rows]!=pairs for rows in (fits,raw,transfer,effects)):
        raise ValueError("missing or duplicate calibration")
    if any(r["frozen_sha256"]!=checksum for r in raw):
        raise ValueError("unmatched checkpoint")
    if Counter(tuple(r[:2]) for r in independent)!=Counter({k:12 for k in pairs}):
        raise ValueError("incomplete independent results")
    if Counter(tuple(r[:2]) for r in executions)!=Counter({k:8 for k in pairs}):
        raise ValueError("incomplete execution results")
    ctrl=[r["controls"] for r in raw]
    masks=[m for c in ctrl for m in c["table"]]
    orders=[o for c in ctrl for o in c["orders"]]
    trees=[t for r in raw for t in r["trees"]]
    probes=[p for t in trees for p in t[2]]
    marker=dict(fits=len(fits),pulses=Counter(len(f["trace"]) for f in fits),
        first_split=Counter(next(i for i,t in enumerate(f["trace"],1) if t[1]!=t[2]) for f in fits),
        bits=Counter(len(f["program"]) for f in fits),
        reverse_missing=sum("test" in f["reverse_missing"] for f in fits),
        masks=len(masks),different_marker=sum(a!=b for a,b,_ in masks),
        different_vector=sum(x[2] for x in masks),errors=sum(c["errors"] for c in ctrl),
        abstain_blank=sum(c["blank"] is None for c in ctrl),
        abstain_off=sum(c["off"] is None for c in ctrl),
        opposite=sum(c["reversed"]==1-f["orientation"] for c,f in zip(ctrl,fits,strict=True)),
        identical_singletons=sum(c["singleton_correct"] and c["singleton"]==f["trace"]
            for c,f in zip(ctrl,fits,strict=True)),
        random_schedules=len(orders),random_full=sum(o[1] for o in orders),random_split=sum(o[2] for o in orders))
    primary=dict(trees=len(trees),depths=Counter(t[0] for t in trees),
        nodes=sum(len(t[3]) for t in trees),positives=sum(e[2] for t in trees for e in t[3]),
        reads=len(probes),read_errors=sum(a!=b for _,a,b in probes),
        impossible=Counter(t[0] for t in trees if t[4][0][2]==0))
    for i,name in enumerate(("learned","fixed","inverted")):
        tests=[t[4][i] for t in trees]
        primary[name]=dict(correct_nodes=sum(s[0] for s in tests),correct_trees=sum(s[1] for s in tests),
            equal_worlds=sum(s[2]==s[3] for s in tests),correct_conflict=sum(s[4] for s in tests))
    sat=dict(trees=len(independent),depths=Counter(r[2] for r in independent),
        nodes=sum(len(r[4]) for r in independent),conflicted_nodes=sum(r[7] for r in independent),
        decisions=sum(len(r[8]) for r in independent),matching_actions=sum(r[4]==r[5] for r in independent))
    for j,name in enumerate(("learned","fixed","inverted","one_wrong"),8):
        sat[name]=sum(r[j]=="1"+"0"*len(r[4]) for r in independent)
    transferred=dict(mask_sizes=Counter(d["probe"]["mask"].bit_count() for d in designs))
    for i,name in enumerate(("designed","first_singleton"),1):
        for label,subset in (("clean",slice(0,1)),("single_loss",slice(1,7)),("both_lost",slice(7,8))):
            pred=[(t[i][1],r["reference"]) for r in transfer for t in r["trials"][subset]]
            transferred[name+"_"+label]=dict(n=len(pred),correct=sum(x==y for x,y in pred),
                                               abstain=sum(x is None for x,_ in pred))
    active=Counter()
    for f in effects:
        j=f["actual_site"]
        a,b=[r[j] for r in f["table"]]
        control=f["controls"]
        active["localised"]+=f["changed"]==[j]
        active["opposite_constants"]+=sorted([a,b])==[[0,0],[1,1]]
        active["no_write"]+=control["blank"]["changed"]==[]
        active["toggle"]+=all(r[j]==[1,0] for r in control["toggle"]["table"])
        active["bad_target_reversed"]+=[r[j] for r in control["bad_target"]["table"]]==[b,a]
        active["bad_all_changed_everywhere"]+=control["bad_all"]["changed"]==[0,1,2]
    execution=dict(fits=len(effects),controls=active,states=sorted({q for f in effects for q,_ in f["log"]}),
        single_state_remaining=Counter(c for f in effects for c in f["one_state_counts"]),
        joint_remaining=Counter(f["remaining"] for f in effects),bits=Counter(len(f["program"]) for f in effects),
        trees=len(executions),depths=Counter(r[2] for r in executions),
        distinct_syntax=len({r[3] for r in executions}),writes=sum(len(r[4]) for r in executions),
        repeated_key=sum(len(r[4])>len({e[1] for e in r[4]}) for r in executions),
        starts=sum(len(r[5]) for r in executions),
        transitions=sum(len(h[0]) for r in executions for h in r[5]))
    for i,name in enumerate(("learned","fixed","inverted","first_wrong"),1):
        execution[name]=dict(all_steps=sum(all(h[0]==h[i] for h in r[5]) for r in executions),
            final_only=sum(all(h[0][-1]==h[i][-1] for h in r[5]) for r in executions),
            wrong_steps=sum(a!=b for r in executions for h in r[5] for a,b in zip(h[0],h[i],strict=True)))
    return dict(markers=marker,shared_keys=primary,satisfiable=sat,rekey=transferred,reference_executor=execution)


if __name__=="__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2,sort_keys=True))
