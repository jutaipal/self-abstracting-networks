"""Recheck the frozen plans on new discrete draws and verify lower bounds."""
from itertools import combinations
from pathlib import Path
import json

import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine, Probe

D = json.loads(Path("design.json").read_text())


def check_witnesses(name,item):
    examples = json.loads((Path("certificates")/(name+".json")).read_text())
    prior = set(item["prior"])
    extra = set(item["menu"])-prior
    limit = item["minimum"]["cost"] if item["minimum"] else len(extra)+1
    cheaper = {",".join(sorted(prior.union(t))) for n in range(limit)
               for t in combinations(sorted(extra),n)}
    assert cheaper.issubset(examples)
    for key,w in examples.items():
        h = w["potential"]
        d = w["role"]
        assert d in item["worlds"][1:] and (not w["shift"] or item["unknown_offset"])
        edges = key.split(",") if key else []
        assert len(w["record"]) == len(edges)
        for edge,z in zip(edges,w["record"]):
            i,j = map(int,edge)
            assert abs(z-h[j]+h[i])<=1 and abs(z-d[j]-w["shift"])<=1
    return len(cheaper)


def decode(item,records):
    plan = item["minimum"]
    probes = [Probe(tuple(w),"signed",np.array(lo),np.array(hi))
              for w,(lo,hi) in zip(plan["words"],plan["intervals"])]
    y = np.array([sum((1 if key[0]=="+" else -1)*records[key[1:]] for key in p.word)
                  for p in probes]).T
    labels = [0]+[1]*(len(item["worlds"])-1)
    calls = [Engine.compatible(labels,probes,row,radius=0) for row in y]
    return y,[a[0] if len(a)==1 else -1 for a in calls]


def simulate(name,item,seed,num):
    rng = np.random.default_rng([seed,num])
    plan = item["minimum"]
    lines = ["row\trep\toffset\tdiagnostic_values\tcall"]
    for row,role in enumerate(item["worlds"]):
        n = 256
        levels = rng.integers(0,1000,(n,4))+2000*np.arange(4)
        offset = rng.integers(-1000,1001,n) if item["unknown_offset"] else np.zeros(n,int)
        rec = {}
        for edge in plan["edges"]:
            i,j = map(int,edge)
            error = rng.integers(-1,2,n)
            rec[edge] = levels[:,j]-levels[:,i]+role[j]+offset+error
            if row==0:
                # Sample the linear interpolant through these levels at
                # its knots. Separate graph and continuum records coincide.
                v = np.arange(4)*8
                smooth = np.array([np.interp(v,np.arange(4)*8,values) for values in levels])
                assert np.array_equal(rec[edge],smooth[:,j]-smooth[:,i]+offset+error)
        observed,calls = decode(item,rec)
        assert calls == [int(row!=0)]*n
        for j,values in enumerate(observed):
            lines.append(f"{row}\t{j}\t{offset[j]}\t"+",".join(map(str,values))+f"\t{calls[j]}")
    Path(f"runs/{name}_{seed}.tsv").write_text("\n".join(lines)+"\n")
    return len(lines)-1


def main():
    assert __debug__
    Path("runs").mkdir(exist_ok=True)
    report = {}
    for k,(name,item) in enumerate(D.items()):
        rec = report[name] = dict(cheaper_certified=check_witnesses(name,item))
        if item["minimum"]:
            rec["correct"] = sum(simulate(name,item,s,k) for s in [742011,742057])
        else:
            assert ",".join(sorted(item["menu"])) in json.loads(
                Path("certificates",name+".json").read_text())
    # An omitted bias mimics the same constant role shift, including
    # when random legitimate measurement errors are present.
    spec = D["uniform"]
    rng = np.random.default_rng(742093)
    p = rng.integers(0,1000,(512,4))+np.arange(4)*2000
    rec = {}
    for edge in spec["minimum"]["edges"]:
        i,j = map(int,edge)
        rec[edge] = p[:,j]-p[:,i]+12+rng.integers(-1,2,512)
    readings,calls = decode(spec,rec)
    report["omitted_offset_calls"] = calls.count(1)
    assert calls.count(1) == 512
    np.savetxt("runs/offset.tsv",readings,fmt="%d")
    Path("runs/summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
