"""Post hoc sensitivity. Compare each ordering against keeping the original."""
from pathlib import Path
import gzip
import json
import sys

from benchmarks.float_primitives.pilot import store


def run(root):
    def read(name):
        return json.loads(gzip.decompress((root/(name+".json.gz")).read_bytes()))
    plans = read("plans")["decisions"]
    scores = read("scores")
    controls = read("controls")["rows"]
    decisions = []
    for panel in controls:
        for arm in ("aligned","weight_null","probe_null"):
            if arm not in panel:
                continue
            rows = {}
            for k,y in panel[arm].items():
                original = plans[k]["original_0.005"]["selected"]["bytes"]
                # The length flag is already in both codes. Freeze before looking at scores.
                use = y["bytes"] < original
                row = rows[k] = dict(use_order=use,bytes=min(original,y["bytes"]))
                for split in ("ordinary","left"):
                    if use:
                        row[split] = y[split]
                    else:
                        z = scores[k][split]["original_0.005"]
                        row[split] = dict(changed=len(z["changed"]),passed=z["passed"],
                                          delta_correct=z["delta_correct"],delta_nll=z["delta_nll"])
            mean_size = sum(r["bytes"] for r in rows.values())/len(rows)
            decisions.append(dict(seed=panel["seed"],arm=arm,rows=rows,mean_bytes=mean_size,
                                  passed=all(r["ordinary"]["passed"] for r in rows.values())))
    store(root/"optional_order.json.gz",decisions)
    observed = decisions[0]["mean_bytes"]
    for arm in ("aligned","weight_null","probe_null"):
        trials = [r for r in decisions if r["arm"]==arm]
        print(arm,len(trials),"mean bytes",sum(r["mean_bytes"] for r in trials)/len(trials),
              "ties",sum(r["mean_bytes"]==observed for r in trials),
              "passes",sum(r["passed"] for r in trials))


if __name__=="__main__":
    run(Path(sys.argv[1]))
