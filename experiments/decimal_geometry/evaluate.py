"""Independent decimal fixtures, controls and scorekeeping. Run from the repo root."""
import csv
import json
import math
import random
import resource
import sys
import time
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np

from inverse import (TRAIN, CHECK, TEST, N, Catalog, codec, common_quotients,
                     first_root_interval, geometry, representations, trajectory)

OUT = Path(__file__).resolve().parent
SEED = 270101
REPS = 128


def fixtures():
    """Machin's identity with exact alternating bounds. Independent Decimal square roots."""
    def atan_bounds(q):
        a = sum(Fraction((-1)**j,(2*j+1)*q**(2*j+1)) for j in range(120))
        return a,a+Fraction(1,241*q**241)
    l5,u5 = atan_bounds(5)
    l239,u239 = atan_bounds(239)
    lo,hi = [int(v*10**N) for v in (16*l5-4*u239,16*u5-4*l239)]
    assert lo == hi
    with localcontext() as ctx:
        ctx.prec = N+40
        def digits(x):
            return format(x,"f")[:N+2]
        s = digits(Decimal(2).sqrt())
        i = int(s.replace('.',''))
        assert i*i <= 2*10**(2*N) < (i+1)**2
        return dict(sqrt2=s, pi=str(lo)[0]+"."+str(lo)[1:],
                    sqrt3=digits(Decimal(3).sqrt()), phi=digits((1+Decimal(5).sqrt())/2),
                    e=digits(Decimal(1).exp()))


def score(truth, prediction):
    if prediction is None:
        return None
    start = 2+TRAIN
    split = start+CHECK
    hits = [x==y for x,y in zip(truth[split:],prediction[split:],strict=True)]
    assert len(hits)==TEST and prediction[:start]==truth[:start]
    return dict(confirm_exact=truth[start:split]==prediction[start:split],
                test_hits=sum(hits), test_exact=all(hits),
                first_test_error_1based=None if all(hits) else hits.index(False)+1)


def controls(catalog, name, prefix, offset):
    records = []
    for i in range(REPS):
        seed = SEED+offset*1000+i
        r = random.Random(seed)
        blocks = [prefix[j:j+4] for j in range(2,len(prefix),4)]
        r.shuffle(blocks)
        for mode,frac in (("perm4","".join(blocks)), ("iid","".join(str(r.randrange(10)) for _ in range(TRAIN)))):
            observed = prefix[:2]+frac
            count = len(catalog.match(observed))
            tail = common_quotients(observed)[1:]
            eligible = int(len(tail)>=20 and len(set(tail))==1)
            records.append((name,seed,mode,observed,count,eligible))
    return records


def main():
    start = time.perf_counter()
    catalog = Catalog()
    truths = fixtures()
    prefixes = {k:v[:2+TRAIN] for k,v in truths.items()}
    primary = ("sqrt2","pi")
    # Everything used for model choice is frozen before accessing the suffixes.
    discovered = {k:catalog.predict(p) for k,p in prefixes.items()}
    reprs = {k:representations(prefixes[k]) for k in primary}
    joint = geometry(*(prefixes[k] for k in primary))
    traces = {}
    for name in primary:
        odes = [q for q in discovered[name]["programs"] if q[0]==1]
        if odes:
            simplest = min(odes,key=lambda q:(abs(q[1])+abs(q[2]),q))
            traces[name] = trajectory(simplest)
    controls_raw = []
    for j,name in enumerate(primary):
        controls_raw.extend(controls(catalog,name,prefixes[name],j))
    scoring = {}
    split = 2+TRAIN+CHECK
    for name,s in truths.items():
        pred = discovered[name]["prediction"]
        scoring[name] = dict(fixture=s, dictionary=score(s,pred))
        if name not in primary:
            continue
        rep = reprs[name]
        adv = s[:split]+str((int(s[split])+1)%10)+s[split+1:]
        test = np.array(list(map(int,s[split:])))
        raw = np.asarray(rep['index']['future'][CHECK:])
        rounded = np.clip(np.rint(raw),0,9).astype(int)
        scoring[name].update(
            cf=score(s,rep["cf_prediction"]), changed_continuation=score(adv,pred),
            uniform_bits_per_digit=math.log2(10), codec_bits_per_digit=codec(prefixes[name][2:],s[split:]),
            projector_test_hits=int(sum(rounded==test)), projector_test_mae=float(np.mean(abs(raw-test))),
            projector_test_worst=float(max(abs(raw-test))),
            uniform_mean_test_mae=float(np.mean(abs(4.5-test))),
            controls={m:dict(trials=REPS, dictionary_hits=sum(t[4]>0 for t in controls_raw
                if t[0]==name and t[2]==m), possible_cf_hits=sum(t[5] for t in controls_raw
                if t[0]==name and t[2]==m)) for m in ("perm4","iid")})
    output = dict(base="65ebd3ce548a2f71b6820e1cf6ae8c5597413342", seed=SEED,
                  split=[TRAIN,CHECK,TEST], dictionary_size=len(catalog.values),
                  dictionary_distinct=len(set(catalog.values.values())),
                  first_root_scaled_endpoints=first_root_interval(), discovered=discovered,
                  representations=reprs, geometry=joint, trajectories=traces, scoring=scoring)
    (OUT/"results.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    with (OUT/"controls.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(("source","seed","mode","prefix","matching_programs","cf_eligible"))
        w.writerows(controls_raw)
    print(json.dumps(dict(python=sys.version.split()[0],numpy=np.__version__,
               seconds=time.perf_counter()-start,linux_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


if __name__=="__main__":
    main()
