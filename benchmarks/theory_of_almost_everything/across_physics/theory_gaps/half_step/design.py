"""Blind designs. The writer sees alternative response laws, never the simulator."""
from itertools import product
import json
from pathlib import Path
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine

# Positive coordinate encodes the prepared sign. Four-state channels use
# only Y and Z. Their V flips the Y coordinate independently in each Z bin.
TYPES=("wave", "eight") + tuple(f"{kind}{i}" for kind in ("passive","reset") for i in range(4))
GROUP=("either","either")+("passive",)*4+("reset",)*4


def score(name,word):
    """Return probability in units of 1/64, without digital rounding."""
    if name in ("wave","eight"):
        x,y,z=0,0,1
        for c in word:
            if c=="U":
                y,z=-z,y
            elif c=="V":
                x,y=-y,x
            else:
                assert c=="M"
                x,y=0,0
        return 32*(1+z)
    # y and z are represented by bits. Refresh gives the hidden sign
    # either value with equal probability, retaining the visible z bit.
    bins=np.array([0,32,0,32])
    for c in word:
        out=np.zeros(4,dtype=int)
        for i,count in enumerate(bins):
            y,z=divmod(i,2)
            if c=="U":
                out[2*(1-z)+y]+=count
            elif c=="V":
                out[2*(y^((int(name[-1])>>z)&1))+z]+=count
            elif name.startswith("reset"):
                assert c=="M" and count%2==0
                out[z]+=count//2
                out[2+z]+=count//2
            else:
                assert c=="M"
                out[i]+=count
        bins=out
    return int(bins[1]+bins[3])


def words(symbols,depth):
    actions={s:(lambda w,s=s:w+s) for s in symbols}
    def read(w):
        if not w:
            return None
        row=[score(k,w) for k in TYPES]
        return row,row
    return Engine.probes("",actions,{"return":read},depth=depth)


def choose(symbols,rows,labels,limit=1):
    for depth in range(1,7):
        ps=words(symbols,depth)
        ps=[type(p)(p.word,p.sensor,p.low[rows],p.high[rows]) for p in ps]
        plan=Engine.design(labels,ps,radius=0,max_readings=limit)
        if plan.indices:
            return dict(depth=depth,gap=int(plan.gap),words=["".join(ps[i].word) for i in plan.indices])
    return None


def echo():
    # Condition on a calibrated UU flip and equal weights of the Z bins
    # after U. At least one bin has at most three states. The period of
    # a reversible orbit in that bin must lie in 1..3. The other bin is free.
    def measure(k):
        if not k:
            return None
        wave=score("wave","U"+"V"*k+"U")
        return [wave,0,0,0],[wave]+[32 if k%period==0 else 64 for period in (1,2,3)]
    for depth in range(1,7):
        ps=Engine.probes(0,{"V":lambda k:k+1},{"return":measure},depth=depth)
        plan=Engine.design([0,1,1,1],ps,radius=0,max_readings=1)
        if plan.indices:
            p=ps[plan.indices[0]]
            return dict(word="U"+"".join(p.word)+"U",gap=int(plan.gap),hi=p.high.tolist())
    raise AssertionError("no echo")


def main():
    assert __debug__
    compare=[0]+list(range(2,6))
    disturbed=[0]+list(range(6,10))
    controls={"passive":choose("UM",compare,[0,1,1,1,1]),
              "disturbed_no_phase":choose("UM",disturbed,[0,1,1,1,1],2),
              "disturbed":choose("UVM",disturbed,[0,1,1,1,1]),
              "joint":choose("UVM",list(range(10)),GROUP,2),
              "all_origins":choose("UVM",list(range(10)),TYPES,2),
              "less_than_eight":echo()}
    assert controls["disturbed_no_phase"] is None and controls["all_origins"] is None
    print(controls)
    Path("design.json").write_text(json.dumps(controls,indent=1)+"\n")


if __name__=="__main__":
    main()
