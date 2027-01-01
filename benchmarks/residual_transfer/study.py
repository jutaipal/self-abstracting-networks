"""Charge true and shuffled codes for exactly the same frozen recipient."""
from pathlib import Path
from time import perf_counter
import sys
import zipfile

import numpy as np

from san.hasa import HiddenOrder, decode_residual, encode_residual, donor_template
from san.hasa.residual_transfer import rounded
from san.hasa.neuron_alignment import match_signatures, response_signatures
from benchmarks.aligned_transfer.study import disrupted, shuffle
from .prepare import (DONORS,TARGETS,OFFSETS,get_models,blocks,read,sha,store)

DRAWS = range(93101,93200)
NULLS = ("weights","images","axes")


def compare(x,y):
    if x.divisor!=y.divisor or len(x.weights)!=len(y.weights):
        raise ArithmeticError("shape changed")
    for a,b in zip(x.weights+x.biases,y.weights+y.biases):
        if a.shape!=b.shape or a.dtype!=b.dtype or a.tobytes()!=b.tobytes():
            raise ArithmeticError("decoded target changed")


def scrambled(t,seed):
    rng = np.random.default_rng(seed)
    indices = [np.arange(t[0].shape[0])]
    indices += [rng.permutation(w.shape[1]) for w in t[:-1]]
    indices.append(np.arange(t[-1].shape[1]))
    return tuple(w[np.ix_(a,b)] for w,a,b in zip(t,indices,indices[1:]))


def assess(net,p,template,order,exact=False):
    blob,bill = encode_residual(net,p,template,order,exact=exact)
    decoded = decode_residual(blob)
    compare(decoded,net if exact else rounded(net,p))
    bill["sha"] = sha(blob)
    return blob,bill


def panel(out,offset):
    targets = read(out/"targets.json.gz")
    nets = get_models(out,offset)
    donors = [k+offset for k in DONORS]
    keys = [k+offset for k in TARGETS]
    x = blocks()[0]["donor_train"][0][:384]
    sig = {k:response_signatures(m,x) for k,m in nets.items()}
    ref = sig[donors[0]]
    maps = {k:HiddenOrder.decode(bytes.fromhex(targets[str(k)]["order"]),(96,64)) for k in nets}
    original = [nets[k] for k in donors]
    aligned = [maps[k].apply(nets[k]) for k in donors]
    real = donor_template(aligned)
    unaligned = donor_template(original)
    arms = {}
    def run(seed):
        if seed is None:
            alternatives = dict(transfer=real,local=None,local_aligned=None,unaligned=unaligned)
        else:
            broken = [shuffle(d,100*seed+k%100) for d,k in zip(aligned,donors)]
            alternatives = dict(weights=donor_template(broken),images=real,axes=scrambled(real,seed))
        rows = {}
        for k in keys:
            row = rows[k] = {}
            model = nets[k]
            target = targets[str(k)]
            for a,t in alternatives.items():
                order = maps[k]
                if a in ("local","unaligned"):
                    order = None
                elif a=="images":
                    order = match_signatures(ref,disrupted(sig[k],100*seed+k%100))
                info = row[a] = {}
                for kind in ("primary","coarse"):
                    p = target[kind][-1]["precision"]
                    b,bill = assess(model,p,t,order)
                    if seed is None:
                        info[kind] = bill
                        if a=="transfer":
                            arms[k,kind] = b
                    else:
                        info[kind] = dict(bytes=bill["bytes"],sha=bill["sha"],
                                   residual=[u["residual"] for u in bill["layers"]],
                                   gains=[u["gain"] for u in bill["layers"]])
                if seed is None:
                    p = target["primary"][-1]["precision"]
                    b,info["exact"] = assess(model,p,t,order,True)
                    if a=="transfer":
                        arms[k,"exact"] = b
                        for layout in ("tree","direct"):
                            raw,bill = encode_residual(model,p,t,order,layout=layout)
                            compare(decode_residual(raw),rounded(model,p))
                            info[layout] = bill
        return rows

    primary = run(None)
    store(out/f"bills{offset}.json.gz",primary)
    for k in keys:
        with zipfile.ZipFile(out/f"{k}.zip","w") as z:
            for kind in ("primary","coarse","exact"):
                z.writestr(zipfile.ZipInfo(kind+".rtp"),arms[k,kind])
    print("paid",offset,[(k,primary[k]["transfer"]["primary"]["bytes"],
                         primary[k]["local"]["primary"]["bytes"]) for k in keys],flush=True)
    draws = {}
    start = perf_counter()
    for seed in DRAWS:
        draws[seed] = run(seed)
        if seed==DRAWS[0] or seed%20==0:
            print(offset,seed,round(perf_counter()-start,3),flush=True)
            store(out/f"draws{offset}.json.gz",draws)
    store(out/f"draws{offset}.json.gz",draws)


if __name__=="__main__":
    panel(Path(sys.argv[1]),int(sys.argv[2]))
