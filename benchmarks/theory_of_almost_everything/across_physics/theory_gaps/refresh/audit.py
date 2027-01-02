"""Confirm the locked design. No fitting or outcome-dependent tuning."""
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine, Probe
from terrain import SEEDS, SIZES, REPEATS, TARGETS, place, press, schedules, simulate, permute


def extend(d):
    signs = np.array([-1 if r in ("G","O") else 1 for _,r,_ in d["rows"]])
    probes = []
    for j,(word,a) in enumerate(list(schedules(d["batch"]))[::2]):
        p = d["batch"][j%6]
        mult = signs if j >= 6 else 1
        lo,hi = np.array(p["low"])*mult, np.array(p["high"])*mult
        probes.append(Probe(tuple(word), a, np.minimum(lo,hi), np.maximum(lo,hi)))
    return probes


def expectation(command, target, reverse, flips):
    # Enumerate the eight hidden triples, two pad states, independent
    # selector and eight attenuation tickets. Scale to counts per 64.
    word, arm = command
    if target == "null":
        x,y = np.array([[0,0,1,1],[0,1,0,1]])
        return int(press(word,x,y).sum()*16)
    g,o,i,pad,choose,t = np.array(list(product(*([range(2)]*5), range(8)))).T
    wt = np.prod([np.where(b==(c=="+"),3,1) for b,c in zip((g,o,i),arm)],axis=0)
    raw = {"G":g,"O":o,"I":i,"GO":g^o,"select":np.where(choose,g,o)}[target[1:]]
    x,y = place(target[0],raw ^ reverse ^ (t<flips),pad)
    assert wt.sum() == 64 * 32
    k = int(wt @ press(word,x,y))
    assert k%32 == 0
    return k//32


def call(d, probes, values):
    kept = Engine.compatible(d["labels"],probes,values,radius=2*d["radius"])
    return "reject" if not kept else kept[0] if len(kept)==1 else "ambiguous"


def contrasts(count, n):
    return (count[...,::2]-count[...,1::2]) * (64/n)


def exact(d, probes, commands):
    assert len(set((tuple(w),a) for w,a in commands)) == 24
    assert [w for w,a in commands[::4]] == [["V","U"],["U"],["0132","U"]]*2
    assert d["batch"][0]["arms"] == ["---","+-+"]
    assert d["batch"][1]["arms"] == ["--+","-+-"]
    assert all(p["arms"] == d["batch"][j%2]["arms"] for j,p in enumerate(d["batch"]))
    assert all(a == (["V","U"],["U"],["0132","U"])[j%12//4]
               for j,(a,_) in enumerate(commands))
    rows = []
    box = np.array(list(product((-6,6),repeat=6)))
    checks = 0
    for j, (axis,route,sign) in enumerate(d["rows"]):
        target = d["labels"][j]
        predictions = []
        for f in ([0,1,2] if route in ("G","O","I") else [0]):
            rates = np.array([expectation(c,target,sign==-1,f) for c in commands])
            y = contrasts(rates,64)
            assert call(d, probes, y) == target
            for point in y[:6]+box:
                assert call(d, probes[:6], point) == target
                checks += 1
            predictions.append(y)
            rows.append([target,sign,f,*rates])
        assert np.array_equal(np.min(predictions,axis=0), [p.low[j] for p in probes])
        assert np.array_equal(np.max(predictions,axis=0), [p.high[j] for p in probes])
    for axis,sign in product("xyp", (-1,1)):
        rates = np.array([expectation(c,axis+"select",sign==-1,0) for c in commands])
        y = contrasts(rates,64)
        assert call(d, probes[:6], y[:6]) == axis+"GO"
        assert call(d, probes, y) == "reject"
        rows.append([axis+"select",sign,0,*rates])
    Path("out/tickets.tsv").write_text("target\tsign\tflips_per_8\t"+
        "\t".join(f"{'.'.join(w)}_{a}" for w,a in commands)+"\n"+
        "".join("\t".join(map(str,row))+"\n" for row in rows))
    return dict(laws=len(rows), corners=checks, contrast_radius=6,
                copied_command="coupled bit for bit", mixture_aliases=6)


def infer(d, probes, count, n):
    # No labels, world indices, seeds, nuisance values or hidden signs.
    return [(call(d, probes[:6], y[:6]),call(d, probes, y)) for y in contrasts(count,n)]


def run(d, probes, commands, seed, n):
    groups = {}
    stats = Counter()
    keys = ["primary","challenge","perm_primary","perm_challenge"]
    for j,target in enumerate(TARGETS):
        count = simulate(seed,n,target,commands)
        calls = infer(d,probes,count,n)
        if target[1:] == "G":
            copy = simulate(seed,n,target,commands,copy=True)
            assert np.array_equal(count,copy)
            stats["copied_panels"] += REPEATS
            stats["copied_called_field"] += sum(a==target for a,b in calls)
        shuffled = permute(seed,n,target,count)
        perm_calls = infer(d,probes,shuffled,n)
        if j%2 == 0:
            raw = ["target\trep\t"+"\t".join(keys)+"\tcounts\tpermuted"]
        for rep,(row,noise,(a,b),(c,e)) in enumerate(zip(count,shuffled,calls,perm_calls)):
            raw.append("\t".join([target,str(rep),a,b,c,e,",".join(map(str,row)),
                                  ",".join(map(str,noise))]))
            for flag,name in ((a,"primary"),(b,"challenge")):
                if target == "null":
                    group,truth = "null","null"
                elif target.endswith("select"):
                    group,truth = "selector","reject"
                else:
                    group,truth = "positive",target
                outcome = ("right" if flag==truth else flag if flag in ("reject","ambiguous","null")
                           else "false_label")
                stats[f"{name}_{group}_{outcome}"] += 1
                if group == "selector" and flag == target[0]+"GO":
                    stats[name+"_selector_as_GO"] += 1
            for flag,name in ((c,"primary"),(e,"challenge")):
                stats[name+"_permuted_"+(flag if flag in ("reject","ambiguous","null")
                                          else "false_label")] += 1
        if j%2 == 1:
            Path(f"out/{seed}_{n}_{j//2}.tsv").write_text("\n".join(raw)+"\n")
        groups[target] = {k:dict(Counter(v)) for k,v in zip(keys,zip(*[x+y for x,y in zip(calls,perm_calls)]))}
    Path(f"out/{seed}_{n}.json").write_text(json.dumps(groups,indent=1,sort_keys=True)+"\n")
    return dict(stats)


def main():
    assert __debug__, "Assertions required"
    Path("out").mkdir(exist_ok=True)
    d = json.loads(Path("design.json").read_text())
    probes = extend(d)
    commands = list(schedules(d["batch"]))
    summary = dict(exact=exact(d,probes,commands),panels={})
    for seed,n in product(SEEDS,SIZES):
        summary["panels"][f"{seed}_{n}"] = run(d,probes,commands,seed,n)
    Path("out/summary.json").write_text(json.dumps(summary,indent=1,sort_keys=True)+"\n")
    print("Checked exact laws, contrast stress, held-out settings, permutations and copied routing.")


if __name__ == "__main__":
    main()
