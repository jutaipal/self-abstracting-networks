"""Score fixed designs using independently executed traffic and storage events."""
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine, Probe

import costs
from terrain import Board, withdraw, raw

ARCH=costs.LABELS
LABEL=("service","PP","GG","PG","GP","service")
OUT=Path("out")
N=128
SEED=270103
SHUFFLE=270104


def probes(plan):
    return [Probe(tuple(p["word"]),p["sensor"],np.array(p["lo"]),np.array(p["hi"]))
            for p in plan["batch"]]


def save(name, rows):
    with (OUT/name).open("w",newline="") as f:
        wr=csv.DictWriter(f,delimiter="\t",fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,separators=(",",":"))+"\n")


def support(chg,q,r):
    values=set()
    for base,a,b in product(range(37*q,38*q),range(-r,r+1),range(-r,r+1)):
        ref,y=raw(chg,q,base,a,b)
        values.add(y-ref)
    return sorted(values)


def certify(grid):
    # Check every possible raw difference at every chosen probe.
    # Cartesian enumeration of all joint outcomes for the two main designs.
    tables=[]
    primary=[]
    for case in grid:
        w,q,r=(case[s] for s in ("w","q","r"))
        for plan in case["front"]:
            batch=probes(plan)
            sets=[]
            for idx,a in enumerate(ARCH):
                windows=[]
                for p in batch:
                    m=withdraw(a,w,1,3,p.sensor,"".join(p.word))
                    ys=support(m,q,r)
                    assert ys==list(range(int(p.low[idx])-2*r,int(p.high[idx])+2*r+1))
                    windows.append(ys)
                sets.append(windows)
            # Each different-label pair has at least one disjoint meter.
            for i,j in product(range(6),repeat=2):
                collide=all(set(x)&set(y) for x,y in zip(sets[i],sets[j]))
                assert collide==(LABEL[i]==LABEL[j])
            if (w,q,r)==(3,2,1):
                for i,windows in enumerate(sets):
                    for key in product(*windows):
                        group=Engine.compatible(LABEL,batch,key,radius=2*r)
                        actual=Engine.compatible(ARCH,batch,key,radius=2*r)
                        assert group==(LABEL[i],) and ARCH[i] in actual
                        primary.append(dict(n=plan["n"],arch=ARCH[i],
                            record=",".join(map(str,key)),group=group[0],possible=",".join(actual)))
            tables.append(dict(w=w,q=q,r=r,peak=plan["n"],size=len(batch),gap=plan["gap"],
                               windows=sets))
    save("support.tsv",primary)
    dump("enclosures.json",tables)
    return len(tables),len(primary)


def execute():
    # Exhaust every start and constant, including 0 and half a turn.
    # Probe selection makes no assumption of a known k or state.
    total=0
    compared=0
    for w in (2,3,4,5):
        m=2**w
        for k,x in product(range(m),repeat=2):
            for a in ARCH:
                board=Board(a,w,k,2,3)
                commands="AABABB"
                path=board.execute(commands,x)
                assert path==tuple((x+k*i)%m for i in (1,2,1,2,1,0))
                assert board.log.launch==board.log.applied==len(commands)
                total+=1
            # Relabel A and B, negate k, swap the rule placements.
            for word in ("AA","BB","AABB","ABA"):
                z=Board("PG",w,k,2,3)
                zz=Board("GP",w,(-k)%m,2,3)
                assert z.execute(word,x)==zz.execute(word.translate(str.maketrans("AB","BA")),x)
                assert (z.log==zz.log and z.occupied()==zz.occupied())
                compared+=1
    return total,compared


def blind(pair):
    rng=np.random.default_rng(SEED)
    batch=probes(pair)
    truth=np.array(LABEL)
    decisions=[]
    records=[]
    challenge=[]
    for block in range(N):
        k,x=map(int,rng.integers(8,size=2))
        # A block shares all starts, constants, preparations, baseline offsets
        # and meter errors. Neither this ordering nor any of those values is
        # given to the decoder. Randomize the order in the stored records.
        offsets=[(int(rng.integers(1000,50001)),int(rng.integers(-1,2)),
                  int(rng.integers(-1,2))) for _ in batch]
        predicted=[""]*6
        for i in rng.permutation(6):
            a=ARCH[i]
            def read(warm,backing):
                readings=[]
                for p,(base,ea,eb) in zip(batch,offsets):
                    m=withdraw(a,3,k,x,p.sensor,"".join(p.word),warm=warm,backing=backing)
                    readings.append(raw(m,2,base,ea,eb))
                return readings,[b-u for u,b in readings]
            readings,answer=read(False,False)
            label=Engine.compatible(LABEL,batch,answer,radius=2)
            actual=Engine.compatible(ARCH,batch,answer,radius=2)
            assert label==(truth[i],)
            assert tuple(v for v,n in zip(ARCH,LABEL) if n==truth[i])==actual
            predicted[i]=label[0]
            records.append(dict(block=block,k=k,x=x,arch=a,raw=json.dumps(readings),
                                group=label[0],admissible=",".join(actual)))
            # Privately preposition both entries, once with and once without
            # access to backing-site storage. Reuse the same meter errors.
            for exposed in (False,True):
                _,obs=read(True,exposed)
                naive=Engine.compatible(LABEL,batch,obs,radius=2)
                private=Engine.compatible(ARCH,batch,obs,radius=2)
                if not exposed:
                    assert naive==("PP",) and private==("PP",)
                # Expanded catalogue, conservatively admitting both cache modes.
                expanded=[]
                for candidate in ARCH:
                    fits=False
                    for warm,expose in ((False,False),(True,False),(True,True)):
                        intervals=[support(withdraw(candidate,3,0,0,p.sensor,"".join(p.word),
                                             warm=warm,backing=expose),2,1) for p in batch]
                        if all(y in allowed for y,allowed in zip(obs,intervals)):
                            fits=True
                    if fits:
                        expanded.append(candidate)
                assert a in expanded
                if not exposed:
                    assert expanded==list(ARCH)
                challenge.append(dict(block=block,arch=a,exposed=int(exposed),
                                 readings=",".join(map(str,obs)),naive=",".join(naive),
                                 expanded=",".join(expanded)))
        decisions.append(predicted)
    save("holdout.tsv",records)
    save("cache.tsv",challenge)
    predicted=np.array(decisions)
    observed=int((predicted==truth).sum())
    shuffle=np.random.default_rng(SHUFFLE)
    null=[]
    for _ in range(999):
        # Permute entire labels within each of 128 matched blocks.
        index=shuffle.random(predicted.shape).argsort(axis=1)
        null.append(int((predicted==truth[index]).sum()))
    (OUT/"null.txt").write_text("\n".join(map(str,null))+"\n")
    hard=[r for r in challenge if r["exposed"]==0]
    visible=[r for r in challenge if r["exposed"]==1]
    return dict(seed=SEED,blocks=N,rows=len(records),group_correct=observed,
                exact_singles=sum("," not in x["admissible"] for x in records),
                null_seed=SHUFFLE,null_mean=float(np.mean(null)),null_max=max(null),
                p_upper=(1+sum(z>=observed for z in null))/1000,
                private_false_unique=sum(x["arch"]!="PP" and x["naive"]=="PP" for x in hard),
                private_all_possible=sum(len(x["expanded"].split(","))==6 for x in hard),
                exposed_naive=Counter(x["naive"] or "none" for x in visible),
                exposed_expanded_size=Counter(len(x["expanded"].split(",")) for x in visible))


def main():
    assert __debug__
    OUT.mkdir()
    grid=json.loads(Path("design/grid.json").read_text())
    plans=json.loads(Path("design/principal.json").read_text())
    tables,windows=certify(grid)
    totals,matched=execute()
    account=costs.audit()
    dump("costs.json",account)
    result=dict(grid=len(grid),batches=tables,primary_windows=windows,
                ordinary_traces=totals,phase_swap=matched,
                packets=account["roundtrips"],cut_cases=len(account["capacity_w_s_t_views"]),
                blind=blind(plans[1]))
    print(result)
    dump("results.json",result)


if __name__=="__main__":
    main()
