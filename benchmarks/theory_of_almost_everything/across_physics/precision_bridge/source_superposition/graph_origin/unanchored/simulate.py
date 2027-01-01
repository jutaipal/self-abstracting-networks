"""Independent held-out simulator and controls for the frozen experiment."""
from collections import defaultdict
import csv
import gzip
import cmath
import json
from pathlib import Path
import numpy as np
from instrument import Search,EPS,candidates,generate,controls,code

OUT = Path("out")
SEEDS = range(75201,75209)
B = 5


def save(name,rows):
    with open(OUT/name,"w") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def oracle(law,setting,gain,relative=1.):
    """Initial radius one, pulse approximation. Evolve relative phase as two amplitudes."""
    scale,harmonic = law
    duration,push,flight,hold,other = setting
    # Centered difference of s/r has derivative -s here.
    h = 1e-6
    impulse = duration*relative*(scale/(1+h)-scale/(1-h))/(2*h)
    velocity = push+impulse
    radius = 1+velocity*gain*flight
    assert radius>0.
    left = cmath.exp(1j*scale*hold/radius)
    right = cmath.exp(1j*scale*hold/other)
    return float(((left*right.conjugate())**harmonic).real)


def digitize(answers,n=B):
    x = np.clip(np.floor((np.asarray(answers)+1)*2**(n-1)),0,2**n-1).astype(int)
    return "".join(format(i,"0"+str(n)+"b") for i in x)


def centers(bits,n=B):
    return [(int(bits[j:j+n],2)+.5)*2**(1-n)-1 for j in range(0,len(bits),n)]


def frozen():
    d = json.loads((OUT/"design.json").read_text())["complete"]
    labels,programs = generate()
    probes = [programs[i] for i in d["indices"]]
    assert [code(p) for p in probes]==d["codes"]
    assert len(probes)==2
    return labels,programs,probes


def main():
    labels,programs,selected = frozen()
    _,static = generate((),0)
    _,limited = generate(("probe","coast"),2)
    _,cheap = generate(depth=2)
    d = json.loads((OUT/"design.json").read_text())
    cheap = [cheap[i] for i in d["depth2"]["indices"]]
    data = []
    hypotheses = candidates()
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for draw in range(32):
            # Common gain and errors across matched counterfactuals.
            g = rng.choice([-1,1])*rng.uniform(.5,1.5)
            alt = rng.choice([-1,1])*rng.uniform(.5,1.5)
            errors = rng.uniform(-EPS,EPS,2)
            pair = [programs[i] for i in rng.choice(len(programs),size=2,replace=False)]
            choices = dict(designed=selected,short=cheap,random=pair,static=static[:2],
                           no_push=[limited[i] for i in rng.choice(len(limited),size=2,replace=False)],
                           drift=selected,reversed=selected,off_grid=selected)
            for policy,batch in choices.items():
                gains = [g,alt if policy=="drift" else g]
                for i,law in enumerate(hypotheses):
                    if policy=="off_grid":
                        if i:
                            continue
                        law = (.75,1)
                    relative = -1 if policy=="reversed" else 1
                    signal = [oracle(law,controls(p),gain,relative) for p,gain in zip(batch,gains)]
                    y = np.array(signal)+errors
                    bits = digitize(y)
                    for mode,yy,radius in (("real",y,EPS),("wire",centers(bits),EPS+2**-B)):
                        ids = Search.compatible(labels,batch,yy,radius=radius)
                        ok = tuple(hypotheses[k] for k in ids)==(law,)
                        data.append(dict(seed=seed,draw=draw,world=i if policy!="off_grid" else -1,
                            policy=policy,mode=mode,gain1=gains[0],gain2=gains[1],relative=relative,
                            program1=code(batch[0]),program2=code(batch[1]),y1=y[0],y2=y[1],bits=bits,
                            survivors="".join(map(str,ids)),correct=int(ok),wrong=int(len(ids)==1 and not ok),
                            ambiguous=int(len(ids)>1),incompatible=int(not ids)))
    # Preserve both readings for every program and all worlds of a seed. Reassign
    # each block of world labels together under the no-association comparison.
    blocks = defaultdict(list)
    for r in data:
        if r["policy"]=="designed" and r["mode"]=="wire":
            blocks[r["seed"]].append(r)
    assert len(blocks)==8
    shuffled = []
    rng = np.random.default_rng(75300)
    for j in range(999):
        maps = {seed:rng.permutation(4).tolist() for seed in SEEDS}
        hits = sum(r["survivors"]==str(maps[s][r["world"]]) for s,group in blocks.items() for r in group)
        shuffled.append(dict(draw=j,hits=hits,permutations=json.dumps(list(maps.values()),separators=(",",":"))))
    save("null.tsv",shuffled)
    save("observations.tsv",data)
    temp = OUT/"observations.tsv"
    compressed = gzip.compress(temp.read_bytes(),mtime=0)
    (OUT/"observations.tsv.gz").write_bytes(compressed)
    assert gzip.decompress(compressed)==temp.read_bytes()
    temp.unlink()
    groups = defaultdict(list)
    for r in data:
        groups[r["policy"],r["mode"]].append(r)
    rows = []
    for (p,m),group in groups.items():
        rows.append(dict(policy=p,mode=m,n=len(group),**{k:sum(r[k] for r in group)
             for k in ("correct","wrong","ambiguous","incompatible")}))
    save("summary.tsv",rows)


if __name__=="__main__":
    main()
