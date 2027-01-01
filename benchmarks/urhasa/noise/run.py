"""Reproduce the finite noisy experiment-design pilot. See PROTOCOL.md."""
import csv
import gzip
import json
import random
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from itertools import product
from pathlib import Path

from san.hasa.urhasa import Inconsistent, Probe, Schema, UrHASA
from .oracle import Oracle, discrepancies, execute

SEED = 91501


def panel(label, n, k, evidence, noise, error, bridge, probes, max_budget):
    model = UrHASA.noisy(*evidence, left=Schema(range(n), {"a": k}),
                          right=Schema(range(n), {"b": k}), arities=(k,),
                          noise=noise, error=error, require_bridge=bridge)
    probes = model.probes if probes is None else probes
    oracle = Oracle(n, k, evidence, noise, error, bridge, probes)
    assert len(oracle.root) == model.world_count
    assert len(oracle.menus) == model.task_count
    rows, plans = [], []
    for budget in range(max_budget+1):
        policy = model.plan(budget, probes)
        tree = oracle.trace(model, policy, oracle.root, budget)
        fixed, batch = oracle.fixed(budget)
        greedy = oracle.greedy(oracle.root, budget)
        assert policy.guaranteed >= max(fixed, greedy)
        rows.append(dict(panel=label, error=str(error), budget=budget, worlds=model.world_count,
                         tasks=model.task_count, initial=model.coverage, adaptive=policy.guaranteed,
                         fixed=fixed, greedy=greedy, worst_cost=policy.worst_cost,
                         first=tree.get("probe", "stop")))
        plans.append(dict(results=rows[-1], tree=tree, best_batch=batch))
    return rows, dict(label=label, input=evidence, noise=noise, prior=bridge, error=str(error),
                      probes=[asdict(q) for q in probes], worlds=oracle.worlds, state=oracle.root,
                      certificates=[v for i, v in sorted(oracle.verified.values())], plans=plans)


def gates(mask, name):
    return [(name, x, (mask >> i) & 1) for i, x in enumerate(product(range(2), repeat=2))]


def binary(rng):
    for a, missing, b in product(range(16), range(4), (1, 7)):
        left = gates(a, "a")
        _, x, _ = left.pop(missing)
        left *= 2
        right = gates(b, "b")*4
        j = rng.randrange(len(right))
        name, args, y = right[j]
        right[j] = (name, args, 1-y)
        rng.shuffle(left)
        rng.shuffle(right)
        for price in ([1, 2] if (a, missing, b) == (7, 0, 1) else [1]):
            label = f"gate-{a}-{missing}-{b}" if price == 1 else "expensive-pair"
            probes = (Probe("left", "a", x), Probe.pair(0, cost=price), Probe("left", "a", left[0][1]))
            for e in (Fraction(0), Fraction(1, 4)):
                yield panel(label, 2, 2, (left, right), 2, e, False, probes, 5 if price == 1 else 8)


def cycles():
    evidence = ([("a", (0,), 1), ("a", (1,), 2)], [("b", (0,), 2), ("b", (1,), 0)])
    for prior, e in product((False, True), (Fraction(0), Fraction(1, 3))):
        yield panel(f"cycles-{int(prior)}", 3, 1, evidence, 1, e, prior, None, 4)


def control():
    """Wrong pairing outside the assumed error model, with an exact identity control."""
    left, right = gates(7, "a"), gates(1, "b")
    kwargs = dict(left=Schema(range(2), {"a": 2}), right=Schema(range(2), {"b": 2}), arities=(2,))
    sets = {}
    rows = list(product(range(2), repeat=2))
    for p in ((0, 1), (1, 0)):
        lab = UrHASA.noisy(left, right, anchors=list(enumerate(p)), **kwargs)
        failures = []
        for d, side in enumerate(("left", "right")):
            for c in lab.core(2, side=side):
                source, target = [(1,1,1,0), (1,0,0,0)][::1-2*d]
                s = [execute(c.source, source, row, "ab"[d]) for row in rows]
                t = [execute(c.target, target, row, "ba"[d]) for row in rows]
                err = discrepancies(s, t, (0, 1), rows)
                if err:
                    failures.append([side, c.source, c.target, err])
        sets[str(p)] = dict(covered=lab.coverage, wrong=len(failures), failures=failures)
        assert bool(failures) == bool(p[0])
    try:
        UrHASA.noisy(left, right, anchors=[(0, 0), (0, 1)], **kwargs)
    except Inconsistent:
        sets["contradictions_rejected"] = True
    else:
        raise AssertionError("conflicting exact anchors accepted")
    return sets


def summary(rows, controls):
    primary = [r for r in rows if r["panel"].startswith("gate-")]
    assert len(primary) == 128*2*6
    # Both hidden bits should have identical scores, despite independent row order and flip.
    seen = {}
    for r in primary:
        _, a, m, b = r["panel"].split("-")
        key = int(a) | (1 << int(m)), m, b, r["error"], r["budget"]
        assert seen.setdefault(key, r["adaptive"]) == r["adaptive"]
    assert len(seen) == len(primary)//2
    out = dict(seed=SEED, verified_policies=len(rows), paired_scores_equal=True, control=controls)
    for e in ("0", "1/4"):
        out[e] = []
        for b in range(6):
            trials = [r for r in primary if r["error"] == e and r["budget"] == b]
            out[e].append(dict(budget=b, panels=len(trials),
                               first=Counter(str(r["first"]) for r in trials),
                               improved=sum(r["adaptive"] > r["initial"] for r in trials),
                               full=sum(r["adaptive"] == r["tasks"] for r in trials),
                               **{f"beats_{key}": sum(r["adaptive"] > r[key] for r in trials)
                                  for key in ["fixed", "greedy"]},
                               **{f"mean_{key}": sum(r[key]/r["tasks"] for r in trials)/len(trials)
                                  for key in ["initial", "adaptive", "fixed", "greedy"]}))
    return out


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    rows, traces = [], []
    for family in (binary(random.Random(SEED)), cycles()):
        for scores, audit in family:
            rows.extend(scores)
            traces.append(audit)
    with (out/"scores.tsv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    raw = json.dumps(traces, sort_keys=True, separators=(",", ":")).encode()
    (out/"plans.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    (out/"summary.json").write_text(json.dumps(summary(rows, control()), sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    start = time.perf_counter()
    run(Path(sys.argv[1]))
    print(f"wall seconds {time.perf_counter()-start:.3f}")
    print("peak RSS KiB (Linux)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
