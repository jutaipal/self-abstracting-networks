"""Frozen scoring and conditional randomization. Never retune here."""
from pathlib import Path
from statistics import mean
from time import perf_counter_ns
import json
import resource
import sys
import zipfile

import numpy as np

from san.hasa import HiddenOrder, decode_residual, donor_template, encode_residual
from san.hasa.residual_transfer import rounded
from benchmarks.primitive_transfer.pilot import check, raw_error
from benchmarks.neural_graph.pilot import rate
from .prepare import get_models, blocks, read, sha, store, DONORS, OFFSETS
from .study import assess, compare, DRAWS, NULLS


def sizes(bills,draws,kind):
    a = [v["transfer"][kind] for v in bills.values()]
    result = {arm:mean(v[arm][kind]["bytes"] for v in bills.values())
              for arm in ("local","transfer","local_aligned","unaligned")}
    result["tail"] = mean(r["tail"] for r in a)
    result["layers"] = layers = {}
    for mode in ("tree","direct","residual","template","gain_bytes","bias"):
        layers[mode] = [mean(r["layers"][j][mode] for r in a) for j in range(3)]
    layers["local"] = [mean(r["local"][kind]["layers"][j]["residual"] for r in bills.values())
                       for j in range(3)]
    result["fraction_tree"] = mean(float(z["layout"]=="tree") for r in a for z in r["layers"])
    result["amortized"] = result["transfer"]-sum(layers["template"])*(1-1/len(a))
    result["direct"] = result["transfer"]+sum(layers["direct"])-sum(layers["residual"])
    result["tree"] = result["transfer"]+sum(layers["tree"])-sum(layers["residual"])
    result["nulls"] = {}
    if kind=="exact":
        # The exact XOR tail is in original order and identical across orderings.
        # The exact flag changes a header value without changing its length.
        return result
    for arm in NULLS:
        values = np.array([mean(u[arm][kind]["bytes"] for u in d.values()) for d in draws.values()])
        by_layer = [mean(u[arm][kind]["residual"][j] for d in draws.values() for u in d.values())
                    for j in range(3)]
        observed = result["transfer"]
        p = (1+int(np.sum(values<=observed)))/(len(values)+1)
        result["nulls"][arm] = dict(mean=float(values.mean()),minimum=float(values.min()),
               maximum=float(values.max()),sd=float(values.std(ddof=1)),
               ties=int((values==observed).sum()),p=p,adjusted=min(1.,p*2) if arm!="axes" else None,
               residual=by_layer,draw_means=values.tolist())
    return result


def evaluate(out,offset,x,y,left,targets):
    bills = read(out/f"bills{offset}.json.gz")
    draws = read(out/f"draws{offset}.json.gz")
    if set(draws)!=set(map(str,DRAWS)) or any(set(d)!=set(bills) for d in draws.values()):
        raise ValueError("incomplete shuffle panel")
    nets = get_models(out,offset)
    info = {kind:sizes(bills,draws,kind) for kind in ("primary","coarse","exact")}
    donors = [nets[k+offset] for k in DONORS]
    def order(k):
        return HiddenOrder.decode(bytes.fromhex(targets[str(k)]["order"]),(96,64))
    aligned = [order(k+offset).apply(d) for k,d in zip(DONORS,donors)]
    t = donor_template(aligned)
    # Additional attribution check. Is compiling the donors necessary?
    raw = tuple(np.where(np.mean(group,axis=0,dtype=float)>=0,1,-1).astype(np.int8)
                for group in zip(*(d.weights for d in aligned)))
    info["sign_changes"] = [int((a!=b).sum()) for a,b in zip(raw,t)]
    rows,times = {},{}
    for k,arms in bills.items():
        m = nets[int(k)]
        p = targets[k]["primary"][-1]["precision"]
        perm = order(k)
        row = rows[k] = dict(scores={},partial={},errors={})
        row["raw_template"] = assess(m,p,raw,perm)[1]
        models = {}
        with zipfile.ZipFile(out/f"{k}.zip") as z:
            for name in ("primary","coarse","exact"):
                b = z.read(name+".rtp")
                prec = targets[k]["coarse" if name=="coarse" else "primary"][-1]["precision"]
                reencoded,a = encode_residual(m,prec,t,perm,exact=name=="exact")
                if reencoded!=b or sha(b)!=arms["transfer"][name]["sha"]:
                    raise ArithmeticError("payload replay differs")
                models[name] = decode_residual(b)
                compare(models[name],m if name=="exact" else rounded(m,prec))
                row["errors"][name] = raw_error(m,models[name])
                if name=="primary":
                    for stage in ("base",0,2,4,6,8,12):
                        model = (decode_residual(b,base_only=True) if stage=="base" else
                                 decode_residual(b,planes=stage))
                        row["partial"][str(stage)] = raw_error(m,model)
                    times[k] = []
                    for _ in range(5):
                        start = perf_counter_ns()
                        payload,_ = encode_residual(m,prec,t,perm)
                        mid = perf_counter_ns()
                        decode_residual(payload)
                        times[k].append((mid-start,perf_counter_ns()-mid))
        for split,inputs in (("ordinary",x),("left",left)):
            scores = row["scores"][split] = {}
            source = m.logits(inputs)
            ref = scores["source"] = rate(y,source)
            for name,model in models.items():
                scores[name],values = check(model,inputs,y,source,ref)
                scores[name]["logit_sha"] = sha(values.tobytes())
                if name=="exact" and source.tobytes()!=values.tobytes():
                    raise ArithmeticError("exact prediction drift")
    info["raw_template"] = mean(v["raw_template"]["bytes"] for v in rows.values())
    info["archive"] = mean(targets[k]["archive_bytes"] for k in rows)
    info["scores"] = {}
    for split in ("ordinary","left"):
        table = info["scores"][split] = {}
        for name in ("source","primary","coarse","exact"):
            sample = [r["scores"][split][name] for r in rows.values()]
            table[name] = {metric:mean(v[metric] for v in sample) for metric in
                ("accuracy","nll","ece","worst_recall","confident_errors","q99_nll","error_auroc")}
            if name!="source":
                table[name].update(passes=sum(v["passed"] for v in sample),
                                  changes=sum(len(v["changed"]) for v in sample),
                                  correct=sum(v["delta_correct"] for v in sample),
                                  worst_delta_nll=max(v["delta_nll"] for v in sample))
    info["partial"] = {k:mean(r["partial"][k] for r in rows.values())
                       for k in ("base","0","2","4","6","8","12")}
    info["error"] = {k:mean(r["errors"][k] for r in rows.values())
                     for k in ("primary","coarse","exact")}
    store(out/f"scores{offset}.json.gz",rows)
    return info,times


def run(out):
    x,y = blocks()[0]["test"]
    left = np.zeros_like(x).reshape(-1,8,8)
    left[:,:,:-1] = x.reshape(-1,8,8)[:,:,1:]
    targets = read(out/"targets.json.gz")
    summary,timings = {},{}
    for offset in OFFSETS:
        summary[offset],timings[str(offset)] = evaluate(out,offset,x,y,left.reshape(-1,64),targets)
    store(out/"summary.json",summary)
    store(out/"timing.json",dict(ns=timings,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    for k,r in summary.items():
        print(k,r["primary"]["transfer"],r["primary"]["local"],r["scores"]["ordinary"]["primary"])
        print({name:(q["mean"],q["p"]) for name,q in r["primary"]["nulls"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
