"""Exploratory falsification. Restore real input correspondence after scrambling."""
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from san.hasa import HiddenOrder, donor_template
from san.hasa.neuron_alignment import match_signatures, response_signatures
from benchmarks.aligned_transfer.study import shuffle
from .study import assess
from .prepare import OFFSETS, read, get_models, blocks, DONORS, TARGETS, store

DRAWS = range(94201,94300)


def run(root,offset):
    x = blocks()[0]["donor_train"][0][:384]
    targets = read(root/"targets.json.gz")
    models = get_models(root,offset)
    donors = [k+offset for k in DONORS]
    recipients = [k+offset for k in TARGETS]
    signatures = {k:response_signatures(m,x) for k,m in models.items()}
    orders = {k:HiddenOrder.decode(bytes.fromhex(targets[str(k)]["order"]),(96,64))
              for k in models}
    bills = read(root/f"bills{offset}.json.gz")
    obs = mean(row["transfer"]["primary"]["bytes"] for row in bills.values())
    draws = {}
    for seed in DRAWS:
        junk = [shuffle(models[k],seed*100+k%100) for k in donors]
        sigs = [response_signatures(d,x) for d in junk]
        draw = draws[seed] = {}
        for arm in ("new_reference","keep_reference"):
            ref = sigs[0] if arm=="new_reference" else signatures[donors[0]]
            aligned = [(m if i==0 and arm=="new_reference" else match_signatures(ref,s).apply(m))
                       for i,(s,m) in enumerate(zip(sigs,junk))]
            t = donor_template(aligned)
            rows = draw[arm] = {}
            for k in recipients:
                order = (orders[k] if arm=="keep_reference" else
                         match_signatures(ref,signatures[k]))
                p = targets[str(k)]["primary"][-1]["precision"]
                _,bill = assess(models[k],p,t,order)
                rows[k] = dict(bytes=bill["bytes"],sha=bill["sha"],
                           residual=[u["residual"] for u in bill["layers"]],
                           gains=[u["gain"] for u in bill["layers"]])
        if seed%20==0:
            store(root/f"rematch{offset}.json.gz",draws)
            print(offset,seed,flush=True)
    store(root/f"rematch{offset}.json.gz",draws)
    for arm in ("new_reference","keep_reference"):
        values = [mean(u["bytes"] for u in d[arm].values()) for d in draws.values()]
        p = (1+sum(t<=obs for t in values))/(1+len(values))
        layers = [mean(v["residual"][i] for d in draws.values() for v in d[arm].values())
                  for i in range(3)]
        print(offset,arm,obs,mean(values),min(values),max(values),p,layers,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))
