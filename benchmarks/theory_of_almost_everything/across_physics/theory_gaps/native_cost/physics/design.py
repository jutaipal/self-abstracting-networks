"""Design on the old gradiometer model. Never load the measured phase column."""
from itertools import combinations, product
import csv
import json
from pathlib import Path
import sys
import numpy as np

from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT/"precision_bridge/source_superposition"
sys.path.insert(0,str(APP))
from matter import prediction

HEIGHTS = tuple(range(-9,10))
GEOM = tuple(product((-.005,0.,.005),(-.020,0.,.020)))
ERROR = 15.0
OUT = Path("out")


def contrast(x, values):
    a,b,c = x
    return values[b]-((c-b)*values[a]+(b-a)*values[c])/(c-a)


def envelope(y):
    return float(min(.95*y.min(),1.05*y.min())), float(max(.95*y.max(),1.05*y.max()))


def gap(interval):
    return max(interval[0],-interval[1])


def design():
    OUT.mkdir(exist_ok=True)
    curves = {h:np.array([1000*prediction(h/100+offset,1,delay=dt)["excess"]
                         for offset,dt in GEOM]) for h in HEIGHTS}
    with (OUT/"profiles.tsv").open("w") as f:
        print("cm","offset_m","delay_s","mrad",sep="\t",file=f)
        for h,row in curves.items():
            for (dx,dt),v in zip(GEOM,row):
                print(h,dx,dt,v,sep="\t",file=f)
    def append(word, h):
        return word+(h,) if not word or word[-1] < h else None

    def read(word):
        if len(word) != 3:
            return None
        lo,hi = envelope(contrast(word,curves))
        return [0.,lo],[0.,hi]

    probes = Engine.probes((),{h:(lambda w,h=h:append(w,h)) for h in HEIGHTS},
                           {"affine_residual":read},depth=3)
    labels = ["affine","phase"]
    # One contrast is three excess measurements, not one instrument shot.
    plan = Engine.design(labels,probes,radius=2*ERROR,max_readings=1)
    assert len(plan.indices)==1
    p = probes[plan.indices[0]]
    # Exhaustive verification via an independent dot product.
    scores = []
    for x,y,z in combinations(HEIGHTS,3):
        weights = np.array([y-z,z-x,x-y],float)/(z-x)
        vals = weights@np.array([curves[x],curves[y],curves[z]])
        lo,hi = envelope(vals)
        scores.append([x,y,z,lo,hi,gap((lo,hi))])
    assert abs(max(t[-1] for t in scores)-plan.gap)<1.e-9
    # Identical prediction enclosures after recoding have no certificate.
    mirror = [type(q)(q.word,q.sensor,np.repeat(q.low[1],2),np.repeat(q.high[1],2)) for q in probes]
    assert not Engine.design(["math","graph"],mirror,radius=0,max_readings=1).indices
    stats = dict(heights_cm=p.word,nominal_mrad=float(contrast(p.word,curves)[4]),
                 envelope_mrad=[float(p.low[1]),float(p.high[1])], settings=len(scores),
                 distinct=plan.candidates,passing=sum(t[-1]>4*ERROR for t in scores),
                 gap_mrad=plan.gap, per_height_limit_mrad=plan.gap/4,
                 remaining_margin_mrad=plan.gap-4*ERROR, recoding_certified=False)
    print(stats)
    (OUT/"design.json").write_text(json.dumps(stats,indent=2)+"\n")
    with (OUT/"search.tsv").open("w") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["left_cm","middle_cm","right_cm","lo_mrad","hi_mrad","distance_mrad"])
        w.writerows(scores)


if __name__=="__main__":
    design()
