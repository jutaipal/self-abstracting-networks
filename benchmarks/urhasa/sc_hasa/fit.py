"""Generate one-step logs and freeze the induction before held-out testing."""
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import numpy as np
import induce as learner
from native import (SCOPS, MIX, SEEDS, sc, raw, ha, concept, key_table, density_conflict)


def data(seed):
    rng = np.random.default_rng([seed, 0])
    perm = rng.permutation(3).tolist()
    calibration = rng.random((12,3))
    calx = [concept(x,"cal").to_vector()[-3:][perm].tolist() for x in calibration]
    opnames = {}
    for side,names in (("A",SCOPS), ("B",tuple(MIX))):
        opnames[side] = {side+str(i):str(n) for i,n in enumerate(rng.permutation(names))}
    observed = {}
    for side in ("A","B"):
        observed[side] = {}
        for symbol,name in opnames[side].items():
            arity = 3 if name=="fuse3" else 2
            logs = {}
            for part, n in (("train",12), ("validation",8)):
                xs = rng.random((n,arity,3))
                ys = [raw(sc(name,row),perm) if side=="A" else ha(name,row) for row in xs]
                logs[part] = (xs.tolist(), np.array(ys).tolist())
            observed[side][symbol] = logs
    # One grounded example. The sign-symmetric alternative is retained.
    anchor = next(k for k,v in opnames["A"].items() if v=="inject")
    rows = []
    for gap in range(128):
        a = (1-F(gap,128))*F(5,16)
        b = a + F(gap,128)
        rows.append((str(a),str(b),density_conflict(float(a),float(b))))
    return dict(permutation=perm, names=opnames, observations=observed,
                calibration=[calx,calibration.tolist()], anchor=(anchor,True), density=rows)


def freeze(seed):
    logs = data(seed)
    coord, next_err = learner.align(*logs["calibration"])
    rng = np.random.default_rng([seed,1])
    inputs = logs["observations"]
    fits = {s:learner.infer(inputs[s],coord if s=="A" else None) for s in ("A","B")}
    if not all(t["pass_gate"] for table in fits.values() for t in table.values()):
        raise ValueError(fits)
    null = []
    for trial in range(32):
        null.append({s:learner.infer(inputs[s],coord if s=="A" else None,rng) for s in ("A","B")})
    grounded = learner.signs(fits["A"], logs["anchor"])
    cut = learner.threshold(logs["density"])
    controls = []
    # Row-permutation of decisions preserves prevalence.
    for _ in range(32):
        rows = logs["density"]
        shuffled = rng.permutation([b for _,_,b in rows])
        controls.append(learner.threshold([(x,y,bool(z)) for (x,y,_),z in zip(rows,shuffled)]))
    native = key_table()
    codes = learner.chart(cut, native)
    right = {s:f for s,f in fits["B"].items()
             if all(F(c).denominator & (F(c).denominator-1)==0 for c in f["coef"])}
    runs = {}
    for label,ops,targets in (("full",3,fits["B"]),("one",1,fits["B"]),("dyadic",3,right)):
        pair = learner.writers(fits["A"],targets,ops)
        runs[label] = {name:learner.save_writer(w)
                       for name,w in (("A",pair.forward),("B",pair.backward))}
        runs[label]["right"] = list(targets)
    return dict(seed=seed, fit=fits, alignment=coord, next_error=next_err,
                signs=grounded, runs=runs, measurements=logs,
                density_cut=cut, chart=codes, native_key_table=[[x,y,c] for (x,y),c in native.items()],
                null=null, density_null=controls)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    dest.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        f=freeze(seed)
        (dest/f"fit_{seed}.json").write_text(json.dumps(f, separators=(",",":"), allow_nan=False)+"\n")
        print(seed,f["measurements"]["names"], f["alignment"], f["density_cut"],len(f["chart"]["keys"]))
        for k,v in f["runs"].items():
            print(k,v["A"]["rules"],v["B"]["rules"], v["A"]["stages"], v["B"]["stages"])
