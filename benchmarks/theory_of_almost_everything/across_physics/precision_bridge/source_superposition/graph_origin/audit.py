"""Check every transmitted program against held-out arrays and original tables."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from decoder import Reader,evaluate
from terrain import OUT,SEEDS,save
from transfer import old,tasks
import csv
import gzip


def table(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(name,"rt") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def value(term,x,y):
    if isinstance(term,int):
        return [x,y][term]
    return (value(term[1],x,y)-value(term[2],x,y))%5


def verify_bridge(data,bridge):
    expressions,mapping = bridge
    def c(s):
        return mapping[int(s[1:])]
    for op,(a,b),out in data["observations"]:
        assert value(expressions["jk".index(op)],c(a),c(b))==c(out)


def grounding(info):
    grouped = defaultdict(list)
    for r in table("out/without_phase.tsv"):
        grouped[r["seed"],r["world"]].append(r)
    mixed = defaultdict(list)
    for t in table("out/mixed.tsv.gz"):
        mixed[t["seed"],t["world"]].append(t)
    results = []
    for (seed,world),models in grouped.items():
        data = mixed[seed,world]
        v, = info[seed]["cases"]["ring2"]["basis"]
        f,r,obs = (np.array([json.loads(e[k]) for e in data]) for k in ("factors","distance","observed"))
        survivors = []
        for m in models:
            q = float(m["scale"])*f.prod(axis=1)*(r**(-int(m["p"]))@v)
            gap = abs(np.exp(1j*(q-obs@v))-1).max()
            if gap<=1e-9:
                survivors.append(m)
        assert len(models)==4 and len(survivors)==1
        results.append(dict(seed=seed,world=world,scalar=len(models),
            scalar_fixed_unit=sum(float(m["scale"])==1 for m in models),
            calibrated=len(survivors),scale=survivors[0]["scale"],readout=survivors[0]["readout"]))
    assert len(results)==16
    save("grounding.tsv",results)


def main():
    assert __debug__
    rules = json.loads((OUT/"rules.json").read_text())
    info = json.loads((OUT/"invariants.json").read_text())
    data = json.loads((OUT/"packets.json").read_text())
    summaries = table("out/lengths.tsv")
    assert len(summaries)==len(data)==576
    n_obs = 0
    scores = []
    decoder_size = Path("decoder.py").stat().st_size
    extra = decoder_size*8+2*decoder_size.bit_length()-1
    common = list(old(rules[str(SEEDS[0])]["primary"]))
    for seed in SEEDS:
        meta = info[str(seed)]
        holdout = list(tasks(seed,"primary",rules[str(seed)]["primary"],meta))+common
        test = {task:(inputs,y) for task,inputs,y,_ in holdout}
        for r in summaries:
            if int(r["seed"])!=seed:
                continue
            bits = data[r["id"]]
            reader = Reader(bits)
            assert len(bits)==int(r["total"])==sum(int(r[i]) for i in ("header","translation","assignments","body"))
            roots,masks,dictionary = reader.read()
            verify_bridge(meta,dictionary)
            assert reader.method==r["method"] and reader.price==int(r["price"])
            expected = {"P2","P4","P6","P8","Q","force"}
            if int(r["full"]):
                expected.update(["G","C"])
            assert set(roots)==expected
            worst = 0.
            for task,code in roots.items():
                inputs,y = test[task]
                pred = evaluate(code,inputs,masks.get(task))
                err = float(np.max(abs(pred-y)))
                assert err<=1e-9 and pred.shape==y.shape
                worst = max(err,worst)
                n_obs += len(y)
            scores.append(dict(id=r["id"],max_error=worst,
                    prediction_bits=len(bits)-int(r["translation"]),
                    packet_bits=len(bits),with_decoder=len(bits)+extra))
    for fragment in (bits[:-1],bits+"0"):
        try:
            Reader(fragment).read()
        except (IndexError,ValueError):
            continue
        raise AssertionError("accepted malformed packet")
    save("decoded.tsv",scores)
    grouped = defaultdict(list)
    for r in summaries:
        grouped[tuple(r[k] for k in ("full","price","indexed","policy","method"))].append(int(r["total"]))
    save("mdl.tsv",[dict(full=f,price=p,indexed=i,policy=g,method=m,min=min(q),median=np.median(q),max=max(q))
                    for (f,p,i,g,m),q in sorted(grouped.items())])
    grounding(info)
    null = table("out/null.tsv.gz")
    assert len(null)==1584 and min(min(float(r["best_phase"]),float(r["best_read"])) for r in null)>1e-9
    topo = table("out/topology.tsv")
    assert len(topo)==72 and max(float(t["max_shift_error"]) for t in topo)<1e-12
    print("Verified all",len(data),"decoders, including the local tables and",n_obs,"scalar predictions counting repeats.")
    print("Maximum decoded error:",max(t["max_error"] for t in scores))
    print("Common decoder:",decoder_size,"source bytes,",extra,"bits with length, given Python and NumPy.")
    print("Checked 72 graph cases, 1584 null permutations and the phase-unit ablation.")


if __name__=="__main__":
    main()
