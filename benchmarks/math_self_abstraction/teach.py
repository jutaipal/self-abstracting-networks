"""Use constructed forms to teach a small neural search policy to compose."""
import sys
import json
from pathlib import Path
import numpy as np
from abstract import learn, score, optimal, encode, decode
from algebra import construct, evaluate, D
from tasks import dataset, check
from recognise import inputs, fit, infer, shortlist, matching
from compositions import combined

SEEDS = (74101, 74107, 74113, 74119, 74123, 74131)


def simulate(lib, seed):
    rng = np.random.default_rng(seed)
    rows, seen = [], set()
    for _ in range(5000):
        i, j = rng.choice(np.arange(1, len(lib)), size=2, replace=False)
        v = lib[i, 0] + lib[j, 0]
        v[0] = int(rng.choice([-1, 1]))*int(rng.integers(25, 101))
        if tuple(v) not in seen:
            rows.append(v)
            seen.add(tuple(v))
        if len(rows)==320:
            break
    assert len(rows)==320
    return np.array(rows)


def trial(seed):
    bank, batches = dataset(seed)
    lib, _ = learn(construct(batches[0][0]), 2)
    synthetic = simulate(lib, seed+282)
    seen = {tuple(v) for _, a, _, _ in batches for v in a}
    tests = {"single":batches[3][1]}
    for cross, name in [(False, "within"), (True, "between")]:
        tests[name] = combined(seed, bank, seen, cross)[0]
    assert not seen.intersection(map(tuple, synthetic))
    ordinary = batches[1][1]
    samples = {"half":ordinary[:320], "observed":ordinary,
               "simulated":np.vstack([ordinary[:320], synthetic])}
    models = {}
    for arm, a in samples.items():
        y = evaluate(a, np.arange(D))
        x = construct(y)
        teacher = optimal(x, lib, 2)
        for view in ("values", "both"):
            models[arm+"_"+view] = (view, fit(inputs(y, x, view), teacher, len(lib), seed+1))

    row = dict(seed=seed, lib=lib[:, 0].tolist())
    for name, truth in tests.items():
        y = evaluate(truth, np.arange(D))
        x = construct(y)
        exact = score(x, lib, 2).min(axis=1)
        scores = {k:infer(model, inputs(y, x, view)) for k,(view,model) in models.items()}
        scores["matches"] = matching(x, lib)
        row[name] = {}
        for arm, logits in scores.items():
            ids = shortlist(logits)
            prices = score(x, lib, 2, ids)
            chosen = ids[np.arange(len(x)), prices.argmin(axis=1)]
            stream = encode(x, lib, 2, chosen)
            check(decode(stream, len(x)), truth)
            loss = prices.min(axis=1)-exact
            assert loss.min()>=0
            row[name][arm] = dict(total=len(stream), minimum=int((loss==0).sum()),
                                  worst=int(loss.max()), regret=int(loss.sum()),
                                  chosen=chosen.tolist())
    return row


if __name__=="__main__":
    out = Path(sys.argv[1])
    rows = [trial(seed) for seed in SEEDS]
    (out/"teaching.json").write_text(json.dumps(rows, separators=(",", ":"))+"\n")
    for label in ("single", "within", "between"):
        for arm in rows[0][label]:
            r = [v[label][arm] for v in rows]
            print(label, arm, sum(v["minimum"] for v in r),
                  round(sum(v["total"] for v in r)/3072, 3), max(v["worst"] for v in r))
