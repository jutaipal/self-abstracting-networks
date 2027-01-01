"""Independent numeric checks of four withheld operations and one out-of-class target."""
import json
from pathlib import Path
import sys
import numpy as np
from forms import solve, pool, inline, evaluate, size
from run import clock, benchmark, SEEDS


def oracle(x):
    ys = []
    for j in range(8):
        a, b = x[:, j], x[:, (j+1)%8]
        ys.extend([a*a, (j+2)*a, np.where(a>=0, 1., -1.), np.sqrt(a*a+b*b)])
    return np.column_stack(ys)


def audit(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, (192, 8))
    y = oracle(x)
    # Anonymous targets, no operator IDs, input assignments or ordering hints.
    order = rng.permutation(y.shape[1])
    shuffled = y[:, order]
    trees, fit_ms = clock(lambda: solve(x, shuffled))
    assert None not in trees
    null = solve(x, shuffled[rng.permutation(len(x))])
    sine = solve(x, np.sin(x[:, :1]))[0]
    (lib, packed, total, candidates), mine_ms = clock(lambda: pool(trees))
    rebuilt = [inline(t, lib) for t in packed]
    assert rebuilt == trees

    # Compare bodies by syntax up to argument renaming, only AFTER fitting and mining.
    a, b = ("xarg", 0), ("xarg", 1)
    identities = {
        "square": ("mul", a, a),
        "scale": ("mul", ("carg", 0), ("xarg", 1)),
        "sign": ("add", ("c", -1), ("mul", ("c", 2), ("step", a))),
        "radial": ("root", ("add", ("mul", a, a), ("mul", b, b)))
    }
    test = np.vstack((np.zeros((1, 8)), rng.uniform(3, 6, (1024, 8))*
                      rng.choice([-1, 1], (1024, 8))))
    correct_order = [rebuilt[i] for i in np.argsort(order)]
    def predict():
        return np.column_stack([evaluate(t, test) for t in correct_order])
    ref, pred = oracle(test), predict()
    assert np.array_equal(ref, pred)
    assert np.array_equal(pred, np.column_stack([evaluate(trees[i], test)
                                                 for i in np.argsort(order)]))
    def present(collection):
        return [k for k, v in identities.items() if v in collection]
    record = dict(seed=seed, order=order.tolist(), trees=trees, candidates=present(candidates),
                  definitions=lib, retained=present(lib), packed=packed,
                  before=1+sum(size(t) for t in trees), after=total,
                  errors=int((pred!=ref).sum()), n=pred.size,
                  shuffled_fits=sum(t is not None for t in null), sine_fit=sine)
    timing = dict(seed=seed, fit_ms=fit_ms, mine_ms=mine_ms,
                  oracle_ms=benchmark(lambda: oracle(test)),
                  tree_ms=benchmark(predict))
    return record, timing


if __name__=="__main__":
    out = Path(sys.argv[1])
    results, times = zip(*(audit(seed) for seed in (72001, *SEEDS)))
    for file, data in [("forms", results), ("forms_timing", times)]:
        (out/(file+".json")).write_text(json.dumps(data, separators=(",", ":"))+"\n")
    print(results[0]["retained"], results[0]["definitions"], results[0]["after"])
