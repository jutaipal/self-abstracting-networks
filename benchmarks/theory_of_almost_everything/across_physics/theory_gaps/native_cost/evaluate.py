"""Run the frozen search and independently evaluate blind records."""
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from search import design, infer, NAMES, MOVES, DRIFT, profile, ERROR
from terrain import observe
from codes import audit


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def run(out):
    out.mkdir(exist_ok=True)
    plans = {ref: design(ref) for ref in ("F", "B")}
    dump(out / "design.json", plans)
    dump(out / "messages.json", audit())
    assert plans["F"]["chosen"] == plans["B"]["chosen"]
    # Check every planned task on a separate executor. A padded FB and F are
    # equal on every word. No timing tag can be read from the terminal states.
    checked = 0
    allwords = [w for k in range(5) for w in product(MOVES, repeat=k)]
    for ref, word in product(plans, allwords):
        outputs = []
        for m in (*NAMES, "padded"):
            pad = m == "padded"
            result = observe("FB" if pad else m, ref, word, 0, 0, 0, pad)
            assert result[-1] == profile(m, ref, word, 0)
            outputs.append(result)
            checked += 1
        assert len({o[2] for o in outputs}) == 1
        assert outputs[0] == outputs[-1]

    # A full grid on new intercepts. Keep all rows, including the boundary.
    grid = {}
    with (out / "grid.tsv").open("w", newline="") as fh:
        t = csv.writer(fh, delimiter="\t", lineterminator="\n")
        t.writerow("ref depth machine offset drift e1 e2 y1 y2 compatible".split())
        for n in (1, 2, 3, 4):
            key = str(n)
            stats = grid[key] = dict(correct=0, ambiguous=0, excluded=0)
            for ref, m, b, s, i, j in product(plans, NAMES, (-73, 101), DRIFT,
                                             range(-ERROR, ERROR+1), range(-ERROR, ERROR+1)):
                batch = ([(1,)*n, (3,)*n] if n < 3 else plans[ref]["depths"][n]["batch"])
                ys = [observe(m, ref, w, b, s, e)[-1] for w, e in zip(batch, (i, j))]
                options = infer(ref, batch, ys)
                t.writerow((ref, n, m, b, s, i, j, *ys, ",".join(options)))
                label = "excluded" if m not in options else ("correct" if len(options) == 1 else "ambiguous")
                stats[label] += 1
            assert stats["excluded"] == 0
            assert bool(stats["ambiguous"]) == (n <= 2)

    # Each block shares error and nuisance draws across three distinct machines.
    # The two reference runs use these same blocks. All decisions are functions
    # of the public batch, the reference and a pair of signed measurements.
    rng = np.random.default_rng(791671)
    order = []
    blind = {ref: [] for ref in plans}
    hidden = []
    for block in range(120):
        b = int(rng.integers(30, 10001)) * int(rng.choice((-1, 1)))
        s = int(rng.choice(DRIFT))
        noise = rng.integers(-ERROR, ERROR+1, size=2).tolist()
        labels = rng.permutation(NAMES).tolist()
        order.append(labels)
        for m in labels:
            hidden.append((block, m, b, s, *noise))
            for ref in plans:
                batch = plans[ref]["chosen"]
                blind[ref].append([observe(m, ref, w, b, s, e) for w, e in zip(batch, noise)])
    pred = {}
    for ref, rows in blind.items():
        guesses = [infer(ref, plans[ref]["chosen"], [v[-1] for v in row]) for row in rows]
        pred[ref] = [g[0] if len(g) == 1 else "?" for g in guesses]
    with (out / "test.tsv").open("w", newline="") as fh:
        t = csv.writer(fh, delimiter="\t", lineterminator="\n")
        t.writerow("block machine offset drift e1 e2 ref write1 run1 write2 run2 y1 y2 decision".split())
        for ref, rows in blind.items():
            for facts, (a, b), guess in zip(hidden, rows, pred[ref]):
                t.writerow((*facts, ref, *a[:2], *b[:2], a[-1], b[-1], guess))
    assert pred["F"] == pred["B"]
    predictions = np.asarray(pred["F"]).reshape(-1, 3)
    labels = np.asarray(order)
    correct = int((predictions == labels).sum())
    assert correct == labels.size
    null = np.random.default_rng(791672)
    # Whole-block restricted randomisation. Each row has exactly one of each label.
    perm = np.argsort(null.random((999, 120, 3)), axis=-1)
    randomized = np.take_along_axis(labels[None, :, :], perm, axis=-1)
    scores = (predictions[None, :, :] == randomized).sum(axis=(1, 2))
    (out / "null.txt").write_text("".join(f"{i}\n" for i in scores))

    false = unresolved = 0
    ref = "F"
    batch = plans[ref]["chosen"]
    with (out / "challenge.tsv").open("w", newline="") as fh:
        t = csv.writer(fh, delimiter="\t", lineterminator="\n")
        t.writerow("block offset drift e1 e2 y1 y2 restricted expanded".split())
        for block, m, b, s, i, j in hidden:
            if m != "FB":
                continue
            ys = [observe(m, ref, w, b, s, e, pad=True)[-1] for w, e in zip(batch, (i, j))]
            narrow = infer(ref, batch, ys)
            wide = infer(ref, batch, ys, padded=True)
            false += narrow == ("F",)
            unresolved += set(wide) == {"F", "FB"}
            t.writerow((block, b, s, i, j, *ys, ",".join(narrow), ",".join(wide)))
    assert false == unresolved == 120
    result = dict(profiles_verified=checked, grid=grid, seed=791671, shuffle_seed=791672,
                  correct=correct, records=int(labels.size), blocks=len(labels),
                  null_mean=float(scores.mean()), null_max=int(scores.max()),
                  p=float((1 + (scores >= correct).sum()) / (1 + len(scores))),
                  padded_misclassified=false, padded_abstained=unresolved)
    dump(out / "summary.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
