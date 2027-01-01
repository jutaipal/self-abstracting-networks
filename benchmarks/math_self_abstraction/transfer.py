"""Exploratory check of whether the recogniser transfers to composed expressions."""
import json
import sys
from pathlib import Path
import numpy as np
from algebra import construct, evaluate, D, P
from abstract import header, score, optimal, bits, encode, decode
from recognise import inputs, fit, infer, shortlist, matching
from tasks import dataset, check
from compositions import combined


def trial(record):
    seed = record["seed"]
    bank, batches = dataset(seed)
    seen = {tuple(a) for _, forms, _, _ in batches for a in forms}
    v = np.array(record["dictionary"], dtype=np.int64)
    lib = np.stack([v, v @ P], axis=1)
    y = batches[1][0]
    x = construct(y)
    teacher = optimal(x, lib, 2)
    models = {view:fit(inputs(y, x, view), teacher, len(lib), seed+1)
              for view in ("values", "both")}
    row = dict(seed=seed, headers=[header(lib[1:], m) for m in range(3)])
    for cross, label in [(False, "within"), (True, "between")]:
        truth, origins = combined(seed, bank, seen, cross)
        assert origins == record[label]["origins"]
        z = evaluate(truth, np.arange(D))
        forms = construct(z)
        logits = {v:infer(model, inputs(z, forms, v)) for v, model in models.items()}
        logits["matches"] = matching(forms, lib)
        exact = score(forms, lib, 2).min(axis=1)
        row[label] = {}
        for name, ranks in logits.items():
            ids = shortlist(ranks)
            k = score(forms, lib, 2, ids).argmin(axis=1)
            selected = ids[np.arange(len(k)), k]
            stream = encode(forms, lib, 2, selected)
            check(decode(stream, len(forms)), truth)
            regret = bits(forms, lib, 2, selected) - (len(lib)-1).bit_length() - exact
            assert regret.min()>=0 and int(regret.sum())==len(stream)-record[label]["mixed"]
            row[label][name] = dict(minimum=int(sum(regret==0)), total=len(stream),
                                    worst=int(regret.max()), selected=selected.tolist())
    return row


if __name__=="__main__":
    out = Path(sys.argv[1])
    data = json.loads((out/"compositions.json").read_text())
    rows = [trial(r) for r in data]
    (out/"transfer.json").write_text(json.dumps(rows, separators=(",", ":"))+"\n")
