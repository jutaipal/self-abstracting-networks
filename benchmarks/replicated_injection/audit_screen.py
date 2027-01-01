"""Discovery-only diagnosis plus a call to the unchanged RSGL v0.5 comparator."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import math
import sys
import numpy as np
from benchmarks.rsgl_v05.variance_component_eb import (
    _gen_vc_task, run_variance_component_trial,
)

MODE = "RandomSign_ZeroMean_CEx"


def screen(x, y):
    """Exactly the train-only score, threshold and shortlist in the parent."""
    scores = []
    for a, b in zip(x, y):
        z = (a - a.mean(0)) / (a.std(0) + 1e-6)
        yc = b - b.mean()
        scores.append(z.T @ yc / (math.sqrt(len(b)) * (yc.std() + 1e-9)))
    score = np.sum(np.array(scores) ** 2, axis=0)
    m = len(y)
    threshold = m + 1.8 * math.sqrt(2 * m) + 0.45 * math.log(len(score))
    ix = np.flatnonzero(score > threshold)
    return ix[np.argsort(score[ix])[::-1]][:10], score


def audit(seed):
    tasks = [_gen_vc_task(MODE, seed + 1009*m, snr_scale=.35) for m in range(8)]
    ix, scores = screen([t[0] for t in tasks], [t[3] for t in tasks])
    truth = {0, tasks[0][6]}
    old = run_variance_component_trial(MODE, "VarianceComponent_EB_v05", seed, snr_scale=.35)
    assert set(old["selected_idx"]) <= set(ix[:2])
    return dict(seed=seed, top10=len(truth.intersection(ix)), top2=len(truth.intersection(ix[:2])),
                kept=len(truth.intersection(old["selected_idx"])), R2=old["test_r2"],
                linear=scores[0], product=scores[tasks[0][6]],
                shortlist=",".join(map(str, ix)), kept_ids=",".join(map(str, old["selected_idx"])))


if __name__ == "__main__":
    target = Path(sys.argv[1])
    with ProcessPoolExecutor(2) as pool, target.open("w",newline="") as f:
        rows = list(pool.map(audit,range(6313,6345)))
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for metric in ["top10","top2","kept"]:
        print(metric, np.bincount([r[metric] for r in rows],minlength=3))
