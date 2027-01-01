"""Independent checks on truth tables, margins, batch selection and labels."""
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from san.hasa.urhasa.batch import BatchUrHASA
from san.hasa.urhasa.experiment import Probe


def check_planner():
    rng = np.random.default_rng(28119)
    # Include multiple nuisance rows per target and non-degenerate intervals.
    for _ in range(128):
        labels = list(range(4)) + [0,1]
        ps = []
        for k in range(7):
            lo = rng.integers(-4,5,len(labels)).astype(float)
            ps.append(Probe((k,),0,lo,lo+rng.integers(0,3,len(labels))))
        r = float(rng.choice([0,.5,1]))
        def margin(ix):
            return min(max(max(ps[t].low[i]-ps[t].high[j],ps[t].low[j]-ps[t].high[i])
                           for t in ix)
                       for i,j in combinations(range(len(labels)),2) if labels[i]!=labels[j])
        answer = BatchUrHASA.design_many(labels,ps,radius=r,max_readings=4)
        for n in range(1,5):
            gap = max(margin(ix) for ix in combinations(range(len(ps)),n))
            if gap > 2*r:
                assert len(answer.indices)==n and gap==answer.gap==margin(answer.indices)
                break
        else:
            assert not answer.indices
    # Three independent binary probes are necessary for eight distinct labels.
    labels = list(range(8))
    ps = [Probe((j,),0,x,x) for j,x in enumerate(np.array(list(product((0.,1.),repeat=3))).T)]
    assert not BatchUrHASA.design_many(labels,ps,radius=.5,max_readings=3).indices
    assert len(BatchUrHASA.design_many(labels,ps,radius=.25,max_readings=3).indices)==3
    try:
        BatchUrHASA.design_many(labels,ps+[ps[0]],radius=0,max_readings=3,limit=1)
    except RuntimeError as e:
        assert str(e)=="batch subset budget exceeded"
    else:
        raise AssertionError("subset limit was ignored")


def check_data():
    summary=json.loads(Path("summary.json").read_text())
    assert sha256(Path("plans.json").read_bytes()).hexdigest()==summary["plan_sha256"]
    spec=json.loads(Path("plans.json").read_text())["complete"]
    xyz=np.array(list(product(range(4),repeat=3)))
    a=xyz[:,0,None]==xyz[None,:,0]
    b=xyz[:,1,None]==xyz[None,:,1]
    masks={():np.ones_like(a), ("pin",):a, ("turn","pin"):b, ("pin","turn","pin"):a&b,
           ("tap",):np.eye(len(a),dtype=bool)}
    envelopes=dict(spec["rows"])
    assert len(envelopes)==len(spec["rows"])
    with open("trials.csv") as fp:
        rows=list(csv.DictReader(fp))
    assert len(rows)==576
    for row in rows:
        truth=row["truth"]
        data=np.unpackbits(np.frombuffer(bytes.fromhex(row["bits"]),dtype=np.uint8))
        dif=data[:,None]!=data[None,:]
        flip=2*float(row["error"])*(1-float(row["error"]))
        measured=json.loads(row["rates"])
        # Enumerate 4^6 ordered pairs and keep those satisfying the replay.
        for i,word in enumerate(spec["probes"]):
            clean=dif[masks[tuple(word)]].mean()
            expected=.5 if truth=="detector" else flip+(1-2*flip)*clean
            assert abs(expected-measured[i])<1e-14
            lo,hi=envelopes[truth][i]
            assert lo<=expected<=hi
        counts=json.loads(row["counts"])
        assert all(0<=x<=summary["pairs"] for x in counts)
        accepted=[lab for lab,box in envelopes.items()
                  if all(box[i][0]-spec["radius"] <= counts[i]/summary["pairs"]
                         <= box[i][1]+spec["radius"] for i in summary["chosen"])]
        assert accepted==[truth] and truth==row["complete"]
    print("verified",len(rows),"records,",len(set(r["bits"] for r in rows)),"unique test tables")


if __name__=="__main__":
    check_planner()
    print("128 independent finite planner comparisons and boundary checks passed")
    check_data()
