"""Post hoc check of a partition-specific, image-independent logit bias."""
from pathlib import Path
import sys
import numpy as np
from san.hasa.interaction_reader import decode
from san.hasa.switch_reader import decode as old_decode
from benchmarks.recipient_transfer.prepare import blocks,exchange,store
from .intervene import masks,summaries
from .confirm import HERE


def pair(net,x,mask):
    u = x.astype(float)/net.divisor
    one = u*mask.ravel()
    h = np.stack([0*u,one,u-one,u])
    for w,b in zip(net.weights[:-1],net.biases[:-1]):
        h = np.maximum(h@w+b,0)
    z = h@net.weights[-1]+net.biases[-1]
    return z[1]+z[2]-z[0],z[3]


def offset(net,training_inputs,mask):
    add,full = pair(net,training_inputs,mask)
    return (full-add).mean(0)


def run(out):
    stats = {}
    for panel in ("trained","permuted","exchanged"):
        if panel=="exchanged":
            data = exchange()[0]
            nets = old_decode((HERE.parent/"nonlinear_transfer/results/exchanged.bin").read_bytes())
        else:
            data = blocks()[0]
            nets = decode((out/(panel+".bin")).read_bytes())
        x,y = data["test"]
        group = {}
        for name,mask in masks().items():
            rows = []
            for net in nets:
                bias = offset(net,data["target_train"][0],mask)
                z,whole = pair(net,x,mask)
                rows.append((z,whole,bias))
            a = np.vstack([r[0] for r in rows])
            v = np.vstack([r[1] for r in rows])
            corrected = np.vstack([z+bias for z,_,bias in rows])
            scores = dict(intact=v,additive=a,adjusted=corrected)
            scores_summary = summaries(scores,np.tile(y,len(rows)))
            group[name] = dict(summary=scores_summary,bias=[b.tolist() for _,_,b in rows],
                               choices={k:z.argmax(1).tolist() for k,z in scores.items()})
            print(panel,name,[(k,r["correct"],r["changed"]) for k,r in scores_summary.items()])
        stats[panel] = group
    store(out/"offsets.json.gz",stats)


if __name__=="__main__":
    run(Path(sys.argv[1]))
