"""Directional check on the other existing test panel and two-hidden-layer models."""
from pathlib import Path
import sys
import numpy as np
from benchmarks.recipient_transfer.prepare import blocks,exchange,store
from san.hasa.switch_reader import decode
from .induce import unpack
from .intervene import assay,masks,summaries
from .location import permutations,additive

HERE = Path(__file__).resolve().parent
KEYS = tuple(range(77201,77209))
SEEDS = tuple(range(43001,43100))


def run(out):
    data,meta = exchange()
    x,y = data["test"]
    if set(meta["indices"]["test"]) & set(blocks()[1]["indices"]["test"]):
        raise ArithmeticError("test image reuse")
    models = decode((HERE.parent/"nonlinear_transfer/results/exchanged.bin").read_bytes())
    writer = unpack((out/"writer.txt").read_text().strip())
    result = {}
    order = np.stack([permutations(x,k) for k in SEEDS])
    for name,mask in masks().items():
        details = {}
        for k,net in zip(KEYS,models,strict=True):
            z,lengths,traces = assay(net,x,mask,writer)
            p = z["intact"].argmax(1)
            q = z["additive"].argmax(1)
            null = []
            for batch in np.array_split(order,9):
                pieces = (x*mask.ravel()[batch]).reshape(-1,64)
                orig = np.tile(x,(len(batch),1))
                null.append(additive(net,orig,pieces).reshape(len(batch),-1))
            pred = np.vstack(null)
            details[k] = dict(measured=summaries(z,y),trace=traces,intact=p.tolist(),
                              additive=q.tolist(),changes=(pred!=p).sum(1).tolist(),
                              correct=(pred==y).sum(1).tolist())
        fields = {}
        for key in ("intact","additive","matched_local","matched_carry","linear_matched_local","linear_matched_carry"):
            fields[key] = {f:sum(v["measured"][key][f] for v in details.values()) for f in ("changed","correct")}
        n = np.sum([v["changes"] for v in details.values()],axis=0)
        print(name,fields,"range",n.min(),n.mean(),n.max(),flush=True)
        result[name] = dict(details=details,totals=fields)
    store(out/"confirmation.json.gz",dict(partitions=result,labels=y.tolist(),indices=meta["indices"]["test"],seeds=list(SEEDS)))


if __name__=="__main__":
    run(Path(sys.argv[1]))
