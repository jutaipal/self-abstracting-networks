"""Compare a fresh study and independent reconstruction to the frozen archive."""
import gzip
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from .study import ARMS, SEEDS, TARGETS, LIMITS


def check(value, name):
    if not value:
        raise ValueError("verification failed for " + str(name))


def bundles(first, other):
    count = arrays = 0
    for k in TARGETS:
        with ZipFile(first/f"{k}.zip") as left, ZipFile(other/f"{k}.zip") as right:
            names = {s+".bin" for s in ("aligned","weight_null","probe_null","cycle","strict")}
            check(set(left.namelist())==set(right.namelist())==names | {"scores.npz"}, k)
            for n in sorted(names):
                check(left.read(n)==right.read(n), (k,n))
                count += 1
            with np.load(io.BytesIO(left.read("scores.npz")),allow_pickle=False) as a, \
                 np.load(io.BytesIO(right.read("scores.npz")),allow_pickle=False) as b:
                check(set(a.files)==set(b.files) and len(a.files)==11, k)
                for name in a.files:
                    u,v = a[name],b[name]
                    check(u.shape==v.shape and u.dtype==v.dtype and u.tobytes()==v.tobytes(), (k,name))
                    arrays += 1
    print(other, count, "programs and", arrays, "label/score arrays equal")


def run(fresh, replay):
    archive = Path(__file__).parent/"results"
    for f in ("maps.json","plans.json.gz","scores.json.gz","bodies.json.gz",
              "controls.json.gz","null_plans.json.gz"):
        check((fresh/f).read_bytes()==(archive/f).read_bytes(),f)
    check((fresh/"scores.json.gz").read_bytes()==(replay/"scores.json.gz").read_bytes(),"replay")
    bundles(archive, fresh)
    bundles(archive, replay)
    timings = json.loads((fresh/"time_ns.json").read_text())
    check(set(timings)=={"prepare",*map(str,TARGETS)},"timing keys")
    for k in TARGETS:
        check(set(timings[str(k)])==set(ARMS),"timing arms")
    plans = json.loads(gzip.decompress((fresh/"plans.json.gz").read_bytes()))["decisions"]
    controls = json.loads(gzip.decompress((fresh/"controls.json.gz").read_bytes()))
    draws = controls["rows"]
    check([r["seed"] for r in draws]==[None,*SEEDS],"shuffle panel")
    for k in map(str,TARGETS):
        check(set(plans[k])=={f"{a}_{e}" for a in ARMS for e in LIMITS},k)
        for arm in ("aligned","probe_null","weight_null"):
            d = draws[0 if arm=="aligned" else 1][arm][k]
            check(d["sha"]==plans[k][arm+"_0.005"]["sha"],(k,arm))
    for arm,s in controls["summary"].items():
        tied_pass = sum(all(x["ordinary"]["passed"] and x["bytes"]==s["observed"]
                            for x in d[arm].values()) for d in draws[1:])
        print(arm, s, "same length and all ordinary passes", tied_pass)
    print(len(plans)*len(ARMS)*len(LIMITS), "selections checked")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
