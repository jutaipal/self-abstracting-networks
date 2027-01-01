"""Known-truth checks of the unchanged attribution specialist on IRON schedules."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from iron import catalog, transfers
from transfer import EDGES, decide, evaluate, panels, rank


def simulate(parts, truth, amplitude, seed):
    rng = np.random.default_rng(seed)
    scale = np.std(parts[0][2])
    a = amplitude * (-1)**(seed % 2) if truth in ("source", "both") else 0.
    b = amplitude * (-1)**((seed // 2) % 2) if truth in ("detector", "both") else 0.
    changed = []
    for s, d, x, _ in parts:
        coeff = .25 + a*(1-2*s) + b*(1-2*d)
        y = coeff*x/scale + rng.standard_normal(len(x))
        changed.append((s, d, x, y))
    return changed


def verify(parts):
    baseline = evaluate(parts)
    flipped = evaluate([(s, 1-d, x, y) for s,d,x,y in parts], [(i,1-j) for i,j in EDGES])
    assert baseline["call"] == flipped["call"]
    for key, val in baseline["rmse"].items():
        np.testing.assert_allclose(val, flipped["rmse"][key], rtol=1e-10)
    exchanged = evaluate([(d, s, x, y) for s,d,x,y in parts], [(j,i) for i,j in EDGES])
    for recoded in (flipped, exchanged):
        np.testing.assert_allclose(baseline['selected_gain_by_pair'],
                                   recoded['selected_gain_by_pair'], atol=1e-12)
    swap = dict(source="detector", detector="source")
    assert swap.get(baseline["call"], baseline["call"]) == exchanged["call"]
    for key, val in baseline["rmse"].items():
        np.testing.assert_allclose(val, exchanged["rmse"][swap.get(key, key)], rtol=1e-10)
    fixed = [(s, s, x, y) for s,d,x,y in parts]
    assert decide(*fixed[:3], 2)[0] == "unidentified"
    s, d, x, y = parts[-1]
    perturb = evaluate(parts[:-1] + [(s,d,x,100-y)])
    for k in ("call", "coeff", "detail"):
        assert perturb[k] == baseline[k]
    assert perturb["rmse"] != baseline["rmse"]
    s,d,_,_ = parts[0]
    keep = s+d > 0
    assert rank(s[keep],d[keep],2)==2 and rank(s,d,2)==3
    return baseline["call"]


def main():
    reg, frames = catalog()
    rows = []
    invariance = {}
    checks = {}
    for i, keys in enumerate(transfers(reg, frames)):
        name = keys[0][0]
        parts = panels([frames[k] for k in keys], "concurrent")
        start = 71800 + 100*i
        invariance[name] = {"observed": verify(parts)}
        for truth in ("common", "source", "detector", "both"):
            for amp in ([0.] if truth=="common" else [.55, .15]):
                counts = Counter()
                for seed in range(start, start+32):
                    trial = simulate(parts, truth, amp, seed)
                    ev = evaluate(trial)
                    if seed == start:
                        replay = simulate(parts, truth, amp, seed)
                        assert evaluate(replay) == ev
                        invariance[name][f"{truth}_{amp}"] = verify(trial)
                    counts[ev["call"]] += 1
                    rows.append(dict(site=name, seed=seed, truth=truth, amplitude=amp,
                        call=ev["call"], site_bits=ev["detail"]["source"][1],
                        serial_bits=ev["detail"]["detector"][1], test_mse_gain=ev["selected_gain"]))
                checks[f"{name}_{truth}_{amp}"] = dict(counts)
                print(name, truth, amp, dict(counts), flush=True)
    assert len(rows) == 672
    with Path("controls.tsv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(invariance_and_replay=invariance, calls=checks, trials=len(rows))
    Path("checks.json").write_text(json.dumps(summary, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
