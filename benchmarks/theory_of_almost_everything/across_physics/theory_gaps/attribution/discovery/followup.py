"""Fresh confirmation, after the first experiment. No minimum mass imposed."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from sample import make_world, NEGATIVE, DOSES
from san.hasa.urhasa.replay import probes, infer, nested


def challenge():
    # Non-nested: a very weak mode is reached by BOTH children.
    # Expected disagreements rounded to integer counts, not random samples.
    p = np.array([.49999995,.49999995,.0000001])
    masks = np.array([[1,0,1],[0,1,1],[1,1,1]])
    n = 2**25
    counts = {w:round(.5*n*((1-.75*masks[list(w)]).prod(axis=0)@p)) for w in probes(3)}
    return dict(n=n,counts=list(counts.values()),truth="crossing",
                inferred=nested(3,counts,n))


def generate():
    worlds = []
    for seed in range(46001,46009):
        rng = np.random.default_rng(seed)
        for kind in ("2","3","4",*NEGATIVE):
            for k in range(1 if kind in NEGATIVE else 4):
                world = make_world(seed,kind,k,rng)
                z = np.array([list(x) for x in world["masks"]],dtype=int)
                # Merge atoms of identical response signature before assigning
                # fresh weights. The original integer masses play no further role.
                masks = np.unique(z,axis=1)
                weights = rng.uniform(.05,3,size=masks.shape[1])
                weights = weights/weights.sum()
                world["masks"] = masks.tolist()
                world.pop("private")
                world["weights"] = weights.tolist()
                worlds.append(world)
    np.random.default_rng(46999).shuffle(worlds)
    return worlds


def main():
    worlds = generate()
    settings = probes(7)
    laws = []
    for w in worlds:
        miss = 1-(np.asarray(w["q"])[:,None]/100)*np.array(w["masks"])
        laws.append([.5*float(miss[list(t)].prod(axis=0) @ w["weights"]) for t in settings])
    rows = []
    summary = {}
    for exp in DOSES:
        n = 2**exp
        batch = np.random.default_rng([47000,exp]).binomial(n,laws)
        counts = [dict(zip(settings,row.tolist(),strict=True)) for row in batch]
        fits = [nested(7,data,n) for data in counts]
        conservative = [infer(7,data,n,floor=0)["status"] for data in counts]
        tally = Counter(tree=0,cut=0,wrong=0,abstain=0,negative_calls=0,unrestricted_calls=0)
        for i,(w,ans,base) in enumerate(zip(worlds,fits,conservative,strict=True)):
            called = ans["status"]=="ok"
            if w["arms"]:
                tally["unrestricted_calls"] += base=="ok"
                if called:
                    success = ans["root"]==w["root"] and ans["arms"]==w["arms"]
                    tally["tree"] += ans["parent"]==w["parent"]
                    tally["cut" if success else "wrong"] += 1
                else:
                    tally["abstain"] += 1
            else:
                tally["negative_calls"] += called
            rows.append(dict(id=i,exp=exp,c=batch[i].tolist(),fit=ans,unrestricted=base))
        summary[exp] = dict(tally)
    summary["counterexample"] = challenge()
    summary["min_mass"] = min(min(w["weights"]) for w in worlds if w["arms"])
    summary["below_1_16"] = sum(min(w["weights"])<1/16 for w in worlds if w["arms"])
    for name,values in [("fresh_key",worlds),("fresh_records",rows)]:
        Path(name+".jsonl").write_text("".join(json.dumps(x,separators=(",",":"))+"\n"
                                                    for x in values))
    Path("fresh.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    main()
