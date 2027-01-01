"""Frozen prediction evaluation. The teacher and labels stay in the evaluator."""
from pathlib import Path
import json
import sys
import numpy as np
from benchmarks.continuous_transfer.intervene import summaries
from san.hasa.part_rule import predict
from .panels import panel,observe,store,read,GROUPS,sha

SEEDS = tuple(range(45001,45100))


def codes(out,group,split):
    calib = json.loads((out/"calibration.json").read_text())[group][split]
    fields = read(out/"rules.json.gz")[group][split]
    result = {}
    for name,txt in fields.items():
        b = bytes.fromhex(txt)
        assert sha(b)==calib[name]["sha"]
        result[name] = (b,calib[name]["scale"])
    return result


def score(values,whole,y):
    # The first dimension indexes models, the second indexes original images.
    # All class labels are used solely for evaluation.
    v = {k:x.reshape(-1,10).astype(float) for k,x in values.items()}
    v["intact"] = whole.reshape(-1,10).astype(float)
    labels = np.tile(y,len(whole))
    summary = summaries(v,labels)
    denom = ((v["intact"]-v["offset"])**2).sum()
    for k,row in summary.items():
        err = v["intact"]-v[k]
        row.update(mse=float(np.mean(err**2)),skill=float(1-np.sum(err**2)/denom),
                   disagreements=[int((a.argmax(1)!=b.argmax(1)).sum())
                     for a,b in zip(v[k].reshape(whole.shape),whole)],
                   affected_images=int(np.count_nonzero((v[k].reshape(whole.shape).argmax(2)
                                                          !=whole.argmax(2)).any(0))))
    return summary


def alignment(values,whole):
    # Permute image residuals identically for all models and all ten score coordinates.
    rows = {}
    for name,base in (("writer","offset"),("writer","linear"),("compact","offset")):
        delta = values[name]-values[base]
        residual = whole-values[base]
        actual = float(np.mean((delta-residual)**2))
        nulls = [float(np.mean((delta[:,np.random.default_rng(k).permutation(delta.shape[1])]-residual)**2))
                 for k in SEEDS]
        rows[name+"_vs_"+base] = dict(actual=actual,nulls=nulls,
                    rank=(1+sum(e<=actual for e in nulls))/(len(nulls)+1))
    return rows


def run(out):
    summary,null = {},{}
    for group in GROUPS:
        nets,d = panel(group)
        x,y = d[2]
        summary[group],null[group] = {},{}
        log = {}
        for split in ("centre","horizontal","checkerboard","vertical"):
            key = "horizontal" if split=="vertical" else split
            rules = codes(out,group,key)
            p,w = observe(nets,x,split)
            predictions = {name:predict(rule,p) for name,(rule,_) in rules.items()}
            summary[group][split] = metrics = score(predictions,w,y)
            null[group][split] = alignment(predictions,w)
            log[split] = dict(part_hash=sha(p.tobytes()),target_hash=sha(w.tobytes()),
                      prediction_hash={k:sha(z.tobytes()) for k,z in predictions.items()},
                      choices={k:z.argmax(2).tolist() for k,z in dict(predictions,intact=w).items()},
                      models=[score({k:v[i:i+1] for k,v in predictions.items()},w[i:i+1],y)
                              for i in range(len(nets))])
            print(group,split,{k:(round(v["skill"],3),v["changed"],v["correct"])
                      for k,v in metrics.items()},flush=True)
        assert len({v["target_hash"] for v in log.values()})==1
        store(out/(group+".json.gz"),dict(labels=y.tolist(),trials=log))
    store(out/"performance.json",summary)
    store(out/"permutations.json.gz",dict(seeds=SEEDS,results=null))


if __name__=="__main__":
    run(Path(sys.argv[1]))
