"""No simulator or observed inputs. The observer knows the command family.
The designer receives competing resource laws, meter assumptions and a cap.
"""
from itertools import combinations, product
import json
from pathlib import Path
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine

ARCH = ("EE","PP","GG","PG","GP","H")
GROUP = ("service","PP","GG","PG","GP","service")
CHANNELS = "PGET"
RANGES = ((3,4,6),(1,2,3,4),(0,1,2))
MAX_SIZE = 12


def public(a, sensor, word, w, warm=False, backing=False, swapped=False):
    """Predicted change in raw units before baseline and quantizer."""
    n = len(word)
    if warm and not (sensor=="G" and backing):
        a = "PP"
    if sensor in ("P","G"):
        return (w+1)*n*a.count(sensor)
    if sensor=="E":
        return 0 if a in ("EE","H") else n
    assert sensor=="T"
    x = word.count("A")
    if swapped:
        x = n-x
    remote = {"PP":0,"PG":n-x,"GP":x}.get(a,n)
    return (2*w+1)*remote


def generate(w, q, cap, channels=CHANNELS, variants=((False,False,False),)):
    """Storage growth or multiset of commands. Order is irrelevant to debits
    in the stated model. Meter differences bracket floor and ceiling."""
    def append(c):
        def step(word):
            if word and (word[0] in "PG" or c in "PG") and c!=word[0]:
                return None
            if c=="A" and "B" in word:
                return None
            return word+(c,)
        return step

    def counter(sensor):
        def read(word):
            if not word or (word[0] in "PG" and sensor!=word[0]):
                return None
            if word[0] in "AB" and sensor not in "ET":
                return None
            value = np.array([public(a,sensor,word,w,*opts) for opts in variants for a in ARCH])
            return value//q, (value+q-1)//q
        return read

    return Engine.probes((),{c:append(c) for c in "PGAB"},
                         {s:counter(s) for s in channels},depth=cap)


def pack(p):
    return dict(sensor=p.sensor,word="".join(p.word),lo=p.low.astype(int).tolist(),
                hi=p.high.astype(int).tolist())


def gaps(labels, probes):
    pairs = [(i,j) for i,j in combinations(range(len(labels)),2) if labels[i]!=labels[j]]
    # Calculate interval separation independently using integers.
    matrix = np.array([[max(int(p.low[i])-int(p.high[j]),int(p.low[j])-int(p.high[i]))
                        for i,j in pairs] for p in probes],dtype=int).reshape(len(probes),len(pairs))
    return pairs,matrix


def cover(labels, probes, r):
    """Exact extension to arbitrary batch sizes by union of pair masks.
    First minimize count. Then maximize the certified minimum separation."""
    pairs, matrix = gaps(labels,probes)
    full = (1<<len(pairs))-1
    if not probes:
        return (),0
    def at(gap):
        masks = [int.from_bytes(row.tobytes(),"little")
                 for row in np.packbits(matrix>=gap,axis=1,bitorder="little")]
        if np.bitwise_or.reduce(np.array(masks,dtype=object)) != full:
            return ()
        keep = {}
        for i,m in enumerate(masks):
            if m:
                keep.setdefault(m,i)
        dp = {0:()}
        for mask,i in keep.items():
            for prior,plan in list(dp.items()):
                reached = mask|prior
                if reached not in dp or len(dp[reached])>len(plan)+1:
                    dp[reached] = plan+(i,)
        return dp[full]
    # +/-r on each of two counters -> +/-2r on their difference.
    best = at(4*r+1)
    if not best:
        return (),0
    gap = 4*r+1
    for g in sorted(set(matrix.ravel()),reverse=True):
        if g<=gap:
            break
        test = at(g)
        if test and len(test)==len(best):
            best,gap = test,int(g)
            break
    return best,gap


def choose(labels, probes, r):
    indices,gap = cover(labels,probes,r)
    # Unmodified API solves the one and two probe cases.
    original = Engine.design(labels,probes,radius=2*r,max_readings=2)
    if len(indices)<=2:
        assert len(original.indices)==len(indices) and original.gap==gap
        indices = original.indices
    else:
        assert not original.indices
    return tuple(probes[i] for i in indices),gap


def search(w,q,r):
    answer = []
    for n in range(1,MAX_SIZE+1):
        probes = generate(w,q,n)
        batch,gap = choose(GROUP,probes,r)
        if batch and (not answer or len(batch)<len(answer[-1]["batch"])):
            answer.append(dict(n=n,gap=gap,batch=list(map(pack,batch))))
        if len(batch)==2:
            break
    return answer


def ablate():
    rows = []
    for mask in range(16):
        channels = "".join(c for i,c in enumerate(CHANNELS) if mask&(1<<i))
        probes = generate(3,2,MAX_SIZE,channels)
        pairs,matrix = gaps(ARCH,probes)
        unresolved = [ARCH[i]+"/"+ARCH[j] for k,(i,j) in enumerate(pairs)
                      if not len(probes) or matrix[:,k].max()<=4]
        plan,gap = choose(GROUP,probes,1)
        rows.append(dict(channels=channels,unresolved=unresolved,
                         batch=[p.sensor+"."+"".join(p.word) for p in plan],gap=gap))
    return rows


def main():
    assert __debug__
    out = Path("design")
    out.mkdir()
    grid = []
    for w,q,r in product(*RANGES):
        front = search(w,q,r)
        grid.append(dict(w=w,q=q,r=r,front=front))
    primary = next(x["front"] for x in grid if (x["w"],x["q"],x["r"])==(3,2,1))
    assert [(b["n"],len(b["batch"])) for b in primary]==[(2,3),(3,2)]
    assert not choose(ARCH,generate(3,2,MAX_SIZE),1)[0]
    swap = generate(3,2,MAX_SIZE,variants=((False,False,False),(False,False,True)))
    unanchored = tuple("split" if a in ("PG","GP") else a for a in GROUP)
    assert not choose(GROUP*2,swap,1)[0]
    plan,gap = choose(unanchored*2,swap,1)
    assert plan
    cache = generate(3,2,MAX_SIZE,variants=((False,False,False),(True,False,False)))
    assert not choose(GROUP*2,cache,1)[0]
    for name,value in (("grid",grid),("channels",ablate()),("principal",primary),
                       ("unanchored",dict(batch=list(map(pack,plan)),gap=gap))):
        (out/(name+".json")).write_text(json.dumps(value,separators=(",",":"))+"\n")
    print("primary",primary)
    print("grid",len(grid),"successful pairs",sum(any(len(d["batch"])==2
                                                    for d in x["front"]) for x in grid))


if __name__=="__main__":
    main()
