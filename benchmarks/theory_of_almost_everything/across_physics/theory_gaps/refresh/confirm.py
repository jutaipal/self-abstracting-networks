"""Independent confirmation after the fair selector was added as a rival."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
from audit import call, contrasts, expectation
from rival import unpack, arms
from terrain import TARGETS, REPEATS, parameters, simulate


def sch(batch):
    # Keep the primary ordering, reuse existing data, generate one new
    # arm per projection. No duplicate arm gets a fresh noisy reading.
    commands = list(dict.fromkeys((p.word,c) for p in batch for c in p.sensor))
    indices = [commands.index((p.word,c)) for p in batch for c in p.sensor]
    assert len(indices)==18 and len(commands)==15
    assert indices[:12]==list(range(12)) and indices[12:]==[0,12,4,13,8,14]
    return commands, indices


def check(d,batch,commands,index):
    assert all(p.sensor == ("---","++-") for p in batch[6:])
    assert len(arms(batch))==15
    checks = 0
    for target,rep in product(TARGETS,range(6)):
        rev,flip = parameters(target,rep)
        truth = np.array([expectation(c,target,rev,flip) for c in commands])
        y = contrasts(truth[index],64)
        assert call(d,batch,y)==target
        checks += 1
    return checks


def shuffled(seed, n, target, data, commands):
    rng = np.random.Generator(np.random.PCG64([seed,n,TARGETS.index(target),993]))
    out = np.empty_like(data)
    for w in dict.fromkeys(w for w,a in commands):
        ix = [i for i,(word,a) in enumerate(commands) if word==w]
        assert len(ix) == 5
        ones = data[:,ix].sum(axis=1)
        for j,i in enumerate(ix[:-1]):
            out[:,i] = rng.hypergeometric(ones,(5-j)*n-ones,n)
            ones -= out[:,i]
        out[:,ix[-1]] = ones
        assert np.array_equal(data[:,ix].sum(axis=1), out[:,ix].sum(axis=1))
    return out


def classify(d,batch,idx,data,n):
    return [call(d,batch,y) for y in contrasts(data[:,idx],n)]


def main():
    assert __debug__, "Assertions required"
    folder = Path("validation")
    folder.mkdir(exist_ok=True)
    d = json.loads(Path("rival.json").read_text())
    d0 = json.loads(Path("design.json").read_text())
    d["radius"] = d0["radius"]
    stage1 = list(map(unpack,d0["batch"]))
    batch = list(map(unpack,d["batch"]))
    cmds,idx = sch(batch)
    stats = dict(settings=cmds,exact=check(d,batch,cmds,idx))
    n = 1024
    for seed in (710317,710333):
        metrics = Counter()
        details = {}
        for j,target in enumerate(TARGETS):
            data = simulate(seed,n,target,cmds)
            noise = shuffled(seed,n,target,data,cmds)
            old = classify(d0,stage1,idx[:12],data,n)
            new = classify(d,batch,idx,data,n)
            perm = classify(d,batch,idx,noise,n)
            if target[1:]=="G":
                fake = simulate(seed,n,target,cmds,copy=True)
                assert np.array_equal(fake,data)
                metrics["copies_as_field"] += new.count(target)
            if j%2==0:
                lines = ["target\trep\told\tnew\tpermuted\tcounts\tshuffled_counts"]
            grp = "null" if target=="null" else ("selector" if target.endswith("select") else "positive")
            for r,(a,b,c) in enumerate(zip(old,new,perm)):
                lines.append("\t".join([target,str(r),a,b,c,",".join(map(str,data[r])),
                                        ",".join(map(str,noise[r]))]))
                for flag,name,truth in ((a,"old_"+grp,target),(b,"new_"+grp,target),
                                        (c,"permuted","null")):
                    outcome = ("right" if flag==truth else flag if flag in ("reject","ambiguous")
                               else "wrong")
                    metrics[name+"_"+outcome] += 1
                if grp=="selector" and a==target[0]+"GO":
                    metrics["old_selector_as_GO"] += 1
            if j%2==1:
                (folder/f"{seed}_{j//2}.tsv").write_text("\n".join(lines)+"\n")
            details[target] = dict(old=dict(Counter(old)),new=dict(Counter(new)),perm=dict(Counter(perm)))
        assert sum(k for name,k in metrics.items() if name.startswith("new_")) == REPEATS*len(TARGETS)
        stats[str(seed)] = dict(metrics)
        (folder/f"{seed}.json").write_text(json.dumps(details,indent=1,sort_keys=True)+"\n")
        print(seed,dict(metrics))
    (folder/"summary.json").write_text(json.dumps(stats,indent=1,sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
