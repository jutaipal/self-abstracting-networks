"""Post-hoc placement check on the existing 96 fresh test maps.
Both nominal inputs are repeated. An optional later copy point can also
capture an added draw before the output of the selected component.
"""
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Writer

LABELS = ("A","B","composition")
RADIUS = 1/128
SEED = 29001
N = 65536


def design(late):
    # Two optional operations act on an unobserved routing state. Only the
    # disagreement enclosure is available. No test maps or rates enter here.
    def sensor(state):
        _, held = state
        stopped = np.array([where in held for where in LABELS])
        return np.where(stopped,0.,3/128), np.where(stopped,1/256,.5)
    def turn(s):
        return (("B" if s[0]=="A" else "A"),s[1])
    def early(s):
        return s
    ops = {"turn":turn,"copy_input":early}
    if late:
        ops["copy_output"] = lambda s: (s[0],s[1] | {s[0]})
    probes = Writer.probes(("A",frozenset()),ops,{"change":sensor},depth=3)
    plan = Writer.design(LABELS,probes,radius=RADIUS)
    assert not Writer.design(LABELS,probes,radius=RADIUS,max_readings=1).indices
    return [probes[i] for i in plan.indices]


def main():
    early,late = design(False),design(True)
    assert not early and len(late)==2
    rng = np.random.default_rng(SEED)
    with open("trials.csv") as f:
        systems = [r for r in csv.DictReader(f) if r["truth"]=="fresh"]
    results = []
    with open("placement.csv","w",newline="") as fp:
        out = csv.writer(fp,lineterminator="\n")
        out.writerow(["block","index","location","disagreement","count1","count2","decision"])
        for r in systems:
            z = np.unpackbits(np.frombuffer(bytes.fromhex(r["bits"]),dtype=np.uint8)).reshape(4,4,4)
            # Independently enumerate latent draws C,D at the same A,B.
            d = sum(int(z[a,b,c]!=z[a,b,k]) for a,b,c,k in product(range(4),repeat=4))/256
            p = float(r["error"])
            flip = 2*p*(1-p)
            for origin in LABELS:
                counts = []
                for probe in late:
                    arm = "A"
                    reuse = False
                    for cmd in probe.word:
                        if cmd=="turn":
                            arm = "B" if arm=="A" else "A"
                        elif cmd=="copy_output":
                            reuse |= (arm==origin)
                        elif cmd!="copy_input":
                            raise ValueError(cmd)
                    rate = flip if reuse else flip+(1-2*flip)*d
                    counts.append(int(rng.binomial(N,rate)))
                call = Writer.compatible(LABELS,late,np.array(counts)/N,radius=RADIUS)
                out.writerow([r["seed"],r["index"],origin,d,*counts,"+".join(call) or "reject"])
                results.append(call==(origin,))
    record = dict(seed=SEED,tests=len(results),correct=sum(results),pairs=N,
                  early=[p.word for p in early],late=[p.word for p in late])
    print(record)
    Path("placement.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    main()
