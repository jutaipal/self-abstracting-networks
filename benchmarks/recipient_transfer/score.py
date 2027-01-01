"""Score fixed programs. Randomization units are entire panels, not individual images."""
from pathlib import Path
from statistics import mean
from time import perf_counter_ns
import resource
import sys
import zipfile

import numpy as np

from san.hasa import decode_recipient, encode_recipient
from san.hasa.residual_transfer import rounded
from benchmarks.residual_transfer.study import compare
from benchmarks.neural_graph.pilot import rate
from benchmarks.primitive_transfer.pilot import check, raw_error
from .prepare import (PANELS, models, read, store, sha, blocks, exchange)

KINDS = ("primary","coarse","fine","exact")


def costs(out,panel):
    arms = read(out/(panel+"_bills.json.gz"))
    draws = read(out/(panel+"_nulls.json.gz"))
    if set(draws)!=set(map(str,range(1,199))) or any(set(d)!=set(arms) for d in draws.values()):
        raise ArithmeticError("incomplete shuffle panel")
    summary = {}
    for kind in KINDS:
        group = summary[kind] = {}
        for name in next(iter(arms.values()))[kind]:
            group[name] = mean(a[kind][name]["bytes"] for a in arms.values())
        ds = [a[kind]["local"]["bytes"]-a[kind]["online"]["bytes"] for a in arms.values()]
        group.update(savings=ds,wins=sum(d>0 for d in ds),mean_saving=mean(ds))
    primary = summary["primary"]
    summary["by_layer"] = {
        name:[mean(a["primary"][name]["layers"][i][field] for a in arms.values())
              for i in range(3)] for name,field in (("local","residual"),("online","bytes"))}
    nulls = summary["nulls"] = {}
    for label,start in (("units",1),("weights",100)):
        rows = []
        for seed in range(start,start+99):
            d = draws[str(seed)]
            rows.append([mean(v["bytes"] for v in d.values()),
                         mean(min(v["bytes"],arms[k]["primary"]["local"]["bytes"])
                              for k,v in d.items())])
        nulls[label] = {}
        for name,values in zip(("raw","fallback"),zip(*rows)):
            ties = sum(x==primary["online"] for x in values)
            p = (1+sum(x<=primary["online"] for x in values))/100
            nulls[label][name] = dict(mean=mean(values),minimum=min(values),maximum=max(values),
                                     ties=ties,p=p,adjusted=min(1.,2*p),draw_means=values)
    return summary


def evaluate(out,panel,targets,table):
    bills = read(out/(panel+"_bills.json.gz"))
    x,y = (blocks() if panel in ("original","repeat") else exchange())[0]["test"]
    left = np.zeros_like(x).reshape(-1,8,8)
    left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    rows,timing = {},{}
    for k,net in models(out,panel).items():
        row = rows[k] = dict(error={})
        programs = {}
        with zipfile.ZipFile(out/f"{k}.zip") as z:
            for kind in KINDS:
                p = targets[str(k)]["primary" if kind=="exact" else kind][-1]["precision"]
                stream = z.read(kind+".rct")
                if sha(stream)!=bills[str(k)][kind]["online"]["sha"]:
                    raise ArithmeticError("wrong payload")
                decoded = programs[kind] = decode_recipient(stream)
                compare(decoded,net if kind=="exact" else rounded(net,p))
                row["error"][kind] = raw_error(net,decoded)
                if kind=="primary":
                    timing[k] = []
                    for _ in range(3):
                        start = perf_counter_ns()
                        b,_ = encode_recipient(net,p)
                        mid = perf_counter_ns()
                        decode_recipient(b)
                        timing[k].append([mid-start,perf_counter_ns()-mid])
                        if b!=stream:
                            raise ArithmeticError("unstable encoding")
        for split,inputs in (("ordinary",x),("left",left.reshape(-1,64))):
            sample = row[split] = {}
            z = net.logits(inputs)
            ref = sample["source"] = rate(y,z)
            for kind,model in programs.items():
                result,yp = check(model,inputs,y,z,ref)
                result["logit_sha"] = sha(yp.tobytes())
                sample[kind] = result
                if kind=="exact" and z.tobytes()!=yp.tobytes():
                    raise ArithmeticError("exact prediction changed")
    for split in ("ordinary","left"):
        group = table[split] = {}
        for kind in ("source",*KINDS):
            r = [v[split][kind] for v in rows.values()]
            values = group[kind] = {key:mean(v[key] for v in r) for key in
                                    ("accuracy","nll","ece","worst_recall","confident_errors",
                                     "q99_nll","error_auroc")}
            if kind!="source":
                values.update(passes=sum(v["passed"] for v in r),delta_correct=sum(v["delta_correct"] for v in r),
                              flips=sum(len(v["changed"]) for v in r),
                              worst_delta=max(v["delta_nll"] for v in r))
    table["weight_error"] = {kind:mean(r["error"][kind] for r in rows.values()) for kind in KINDS}
    table["archive"] = mean(targets[str(k)]["archive_bytes"] for k in rows)
    store(out/(panel+"_scores.json.gz"),rows)
    return timing


def run(out):
    summary = {panel:costs(out,panel) for panel in PANELS}
    targets = read(out/"targets.json.gz")
    timing = {}
    for panel,table in summary.items():
        timing[panel] = evaluate(out,panel,targets,table)
        print(panel,table["primary"]["mean_saving"],table["ordinary"]["primary"]["passes"],
              table["ordinary"]["primary"]["flips"],flush=True)
    store(out/"summary.json",summary)
    store(out/"timing.json",dict(ns=timing,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=="__main__":
    run(Path(sys.argv[1]))
