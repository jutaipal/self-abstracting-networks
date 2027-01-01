"""Post hoc control. Randomize mask membership within intensity ties per digit."""
from pathlib import Path
import sys
import numpy as np
from benchmarks.recipient_transfer.prepare import blocks,store,read
from san.hasa.interaction_reader import decode
from .intervene import masks,relu


def permutations(x,seed):
    # Slots of equal intensity are exchangeable under the intensity-only comparison.
    tie = np.random.default_rng(seed).random(x.shape)
    order = np.argsort(x+tie,axis=1,kind="stable")
    rank = np.argsort(np.argsort(x,axis=1,kind="stable"),axis=1)
    p = np.take_along_axis(order,rank,axis=1)
    assert np.array_equal(np.take_along_axis(x,p,axis=1),x)
    return p


def additive(model,original,parts):
    blank = np.zeros((1,64),float)
    h = np.concatenate((blank,parts,original-parts))/model.divisor
    for w,b in zip(model.weights[:-1],model.biases[:-1]):
        h = relu(h@w+b)
    l,r = np.split(h[1:],2)
    return ((l+r-h[0])@model.weights[-1]+model.biases[-1]).argmax(1)


def run(out):
    x,y = blocks()[0]["test"]
    mask = np.stack([v.ravel() for v in masks().values()])
    keys = list(masks())
    seeds = list(range(42001,42100))
    idx = [np.broadcast_to(np.arange(64),x.shape)]+[permutations(x,k) for k in seeds]
    for tag in ("trained","permuted"):
        previous = read(out/(tag+".json.gz"))["partitions"]
        models = decode((out/(tag+".bin")).read_bytes())
        base = np.asarray(previous[keys[0]]["predictions"]["intact"]).reshape(len(models),-1)
        batches = []
        for part in np.array_split(np.asarray(idx),10):
            selected = mask[:,part]
            parts = (selected*x).reshape(-1,64)
            originals = np.tile(x,(len(part)*len(mask),1))
            pred = [additive(m,originals,parts) for m in models]
            batches.append(np.asarray(pred,dtype=np.int8).reshape(len(models),len(mask),-1,len(y)))
        pred = np.concatenate(batches,axis=2)
        stats = {}
        for i,name in enumerate(keys):
            assert np.array_equal(pred[:,i,0,:].ravel(),previous[name]["predictions"]["additive"])
            changed = pred[:,i]!=base[:,None]
            correct = pred[:,i]==y
            flips = changed.sum((0,2))
            hits = correct.sum((0,2))
            def summarize(t):
                return dict(real=int(t[0]),mean=float(t[1:].mean()),low=int(t[1:].min()),
                            high=int(t[1:].max()),rank_low=(1+int((t[1:]<=t[0]).sum()))/len(t),
                            rank_high=(1+int((t[1:]>=t[0]).sum()))/len(t))
            stats[name] = dict(changed=summarize(flips),correct=summarize(hits))
            print(tag,name,stats[name],flush=True)
            store(out/f"{tag}_{name}.json.gz",dict(seeds=[None]+seeds,
                  changed=changed.sum(2).tolist(),correct=correct.sum(2).tolist(),
                  by_image_changed=changed.sum(0).tolist(),by_image_correct=correct.sum(0).tolist()))
        store(out/f"{tag}_location.json",stats)


if __name__=="__main__":
    run(Path(sys.argv[1]))
