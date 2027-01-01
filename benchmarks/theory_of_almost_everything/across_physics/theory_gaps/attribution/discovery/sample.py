"""Generate finite worlds and paired counts. The solver never sees this key."""
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

DOSES = (12,16,20,22,25)
M = 7
NEGATIVE = {
    "chain":[-1,0,1,2,3,4,5],
    "forest":[-1,0,1,0,-1,4,4],
    "crossing":[-1,0,0,1,1,2,2],
    "tie":[-1,0,0,1,1,2,2],
}


def tree(arms,tail,rng):
    # Start with all direct inputs. Extend random subtrees independently.
    parent = [-1]+[0]*tail+[tail]*arms
    while len(parent)<M:
        parent.append(int(rng.integers(tail+1,len(parent))))
    return parent


def make_world(seed,kind,variant,rng):
    if kind in NEGATIVE:
        parent = NEGATIVE[kind]
        root = -1
    else:
        root = variant//2
        parent = tree(int(kind),root,rng)
    units = np.ones(M,dtype=int)
    if root!=-1 and variant%2==0:
        units[root] = 0
    for _ in range(16-int(units.sum())):
        units[rng.choice(np.flatnonzero(units))] += 1
    # Each of sixteen equally likely hidden modes contributes 1/16 of the output.
    owner = np.repeat(np.arange(M),units)
    hit = np.zeros((M,16),dtype=bool)
    for j,p in enumerate(owner):
        while p!=-1:
            hit[p,j] = True
            p = parent[p]
    if kind=="crossing":
        hit[1] |= owner==5
    if kind=="tie":
        hit[4] = hit[3]
    ids = rng.permutation(M)
    lookup = np.argsort(ids)
    rates = rng.integers(50,95,size=M)
    arms = [] if root<0 else sorted(int(lookup[i]) for i in range(M) if parent[i]==root)
    return dict(seed=seed, kind=kind,variant=variant, q=rates.tolist(),
                masks=["".join(str(int(v)) for v in r) for r in hit[ids]],
                parent=[int(lookup[parent[i]]) if parent[i]>=0 else -1 for i in ids],
                root=int(lookup[root]) if root>=0 else -1,arms=arms,
                private=int(units[root]) if root>=0 else -1)


def probabilities(world, settings):
    # A shared active mode is drawn uniformly. Each successful capture makes
    # the two bits equal. When none succeeds the two readings are independent.
    masks = np.array([list(x) for x in world["masks"]],dtype=int)
    q = np.array(world["q"])/100
    fail = 1-masks*q[:,None]
    return np.array([.5*fail[list(w)].prod(axis=0).mean() for w in settings])


def main():
    words = [tuple(w) for w in json.loads(Path("survey.json").read_text())["words"]]
    triples = list(combinations(range(M),3))
    worlds = []
    for seed in range(36001,36009):
        rng = np.random.default_rng(seed)
        for arms in ("2","3","4"):
            for v in range(4):
                worlds.append(make_world(seed,arms,v,rng))
        for neg in NEGATIVE:
            worlds.append(make_world(seed,neg,0,rng))
    np.random.default_rng(36999).shuffle(worlds)
    Path("key.jsonl").write_text("".join(json.dumps(w,separators=(",",":"))+"\n" for w in worlds))
    rates = np.array([probabilities(w,words) for w in worlds])
    unseen = np.array([probabilities(w,triples) for w in worlds])
    for exp in DOSES:
        rng = np.random.default_rng([37000,exp])
        samples = rng.binomial(2**exp,rates)
        with open(f"n{exp}.csv","w",newline="") as fp:
            csv.writer(fp,lineterminator="\n").writerows(samples)
    rng = np.random.default_rng(37100)
    with open("unseen.csv","w",newline="") as fp:
        csv.writer(fp,lineterminator="\n").writerows(rng.binomial(2**25,unseen))
    # Persistent actuator faults. Second attempt repeats the first success
    # or failure. Keep the same singles and mixed observations in scoring.
    fail = np.random.default_rng(37200)
    with open("sticky.csv","w",newline="") as fp:
        csv.writer(fp,lineterminator="\n").writerows(
            fail.binomial(2**25,rates[:,[words.index((i,)) for i in range(M)]]))


if __name__ == "__main__":
    main()
