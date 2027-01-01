"""Locked calibration and experiment-choice pilot. Run as a module."""
import csv
import gzip
import json
import random
import resource
import sys
import time
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path

from san.hasa.urhasa import DiscoveryLimit, Inconsistent, Probe, Schema, UrHASA, calibrate
from ..noise.oracle import Oracle, discrepancies, execute, truth
from ..noise.run import gates

SEEDS = ((91871, 1), (91872, 6), (91873, 11))
PRICES = ((1, 1), (1, 2), (2, 1))
RISK = Fraction(1, 10)
H = 41
BLOCKS = 19
LEFT = Schema((0, 1), {"a": 2})
RIGHT = Schema((0, 1), {"b": 2})


def panels():
    for seed, rate in SEEDS:
        rng = random.Random(seed)

        def flip():
            return int(rng.randrange(1000) < rate)

        for mask, j in product(range(16), range(2)):
            pairs = []
            for _ in range(H*BLOCKS):
                hidden = rng.randrange(2)
                pairs.append((hidden ^ flip(), hidden ^ flip()))
            stream = [flip() for _ in range(H)]
            a, b = gates(mask, "a"), gates(1, "b")
            weak = a[j]
            raw = [weak] + (a[:j]+a[j+1:])*5 + b*5
            assert len(raw) == H-5
            obs = [(name, x, y ^ err) for (name, x, y), err in zip(raw, stream)]
            p = rng.randrange(2)
            w = tuple(y for _, _, y in a), tuple(y for _, _, y in b), (p, 1-p)
            yield dict(panel=f"{seed}-{mask}-{j}", seed=seed, rate_per_mille=rate, truth=w,
                       pairs=pairs, stream=stream, observations=(obs[:16], obs[16:]), weak=weak[1])


def run_hidden(lab, policy, menu, world, stream, error):
    """Use the hidden truth only for a separate deployment audit."""
    transcript = []
    for noise in stream:
        if policy.experiment is None:
            break
        q = policy.experiment
        answer = truth(world, q) ^ noise
        transcript.append([menu.index(q), answer])
        try:
            lab = lab.observe(q, answer)
        except Inconsistent:
            return dict(history=transcript, rejected=True)
        policy = policy.after(answer)
    assert policy.experiment is None
    invalid = 0
    rows = tuple(product(range(2), repeat=2))
    for d, side in enumerate(("left", "right")):
        for c in lab.core(2, side=side):
            s = [execute(c.source, world[d], x, "ab"[d]) for x in rows]
            t = [execute(c.target, world[1-d], x, "ba"[d]) for x in rows]
            # Each permutation on two values is its own inverse.
            invalid += discrepancies(s, t, world[2], rows) > error*4
    return dict(history=transcript, rejected=False, covered=lab.coverage, invalid=invalid)


def check_panel(rec, error, rows):
    evidence = rec["observations"]
    base = Probe("left", "a", rec["weak"]), Probe.pair(0)
    run = UrHASA.calibrated(*evidence, left=LEFT, right=RIGHT, budget=5, pairs=rec["pairs"],
                            risk=RISK, error=error, probes=base, arities=(2,))
    n = rec["bound"]
    assert n == run.calibration.bound
    record = dict(error=str(error), schedules=[])
    for prices in PRICES:
        menu = tuple(replace(q, cost=c) for q, c in zip(base, prices))
        oracle = Oracle(2, 2, evidence, n, error, False, menu)
        assert len(oracle.root) == run.lab.world_count and len(oracle.menus) == run.lab.task_count
        entry = dict(prices=prices, plans=[])
        for budget in range(6):
            # All sub-budgets fit the one predeclared horizon. Do not recalibrate.
            panel = replace(run, budget=budget, probes=menu)
            decision = panel.decide()
            policy = decision.policy
            tree = oracle.trace(panel.lab, policy, oracle.root, budget)
            forced = {}
            for j, q in enumerate(menu):
                if q.cost <= budget:
                    forced[q] = min(oracle.optimum(s, budget-q.cost)
                                    for s in oracle.branches(oracle.root, j).values())
            assert dict(decision.scores) == forced
            assert (decision.repeat, decision.new) == tuple(forced.get(q) for q in menu)
            assert policy.guaranteed == max([decision.stop, *forced.values()])
            greedy = oracle.greedy(oracle.root, budget)
            assert greedy <= policy.guaranteed
            label = decision.action
            if label == "stop":
                assert decision.stop == policy.guaranteed
            elif len(forced) == 1:
                label = "only_" + label
            elif decision.repeat == decision.new:
                label = "tie"
            else:
                assert label == ("repeat" if decision.repeat > decision.new else "new")
            row = dict(panel=rec["panel"], error=str(error), repeat_price=prices[0],
                       new_price=prices[1], budget=budget, bound=n, worlds=panel.lab.world_count,
                       tasks=panel.lab.task_count, stop=decision.stop, repeat=decision.repeat,
                       new=decision.new, optimum=policy.guaranteed, greedy=greedy, label=label,
                       action=decision.action, cost=policy.worst_cost)
            rows.append(row)
            entry["plans"].append(tree)
            if budget == 5 and prices == (1, 1):
                deployment = run_hidden(panel.lab, policy, menu, rec["truth"], rec["stream"][-5:], error)
                record["deployment"] = deployment
                if not rec["overflow"]:
                    assert not deployment["rejected"] and not deployment["invalid"]
        entry["worlds"] = oracle.worlds
        entry["state"] = oracle.root
        entry["certificates"] = [v for _, v in sorted(oracle.verified.values())]
        record["schedules"].append(entry)
    return record


def summarize(data, rows):
    stats = dict(panels=len(data), policies=len(rows),
                 overflow=sum(r["overflow"] for r in data),
                 caps=Counter(r["bound"] for r in data),
                 failures=Counter(r["failure"] for r in data if "failure" in r),
                 choices=Counter(r["label"] for r in rows), groups=[])
    deployments = [a["deployment"] for r in data for a in r["arms"]]
    stats["deployment"] = dict(runs=len(deployments),
                               rejected=sum(x["rejected"] for x in deployments),
                               covered=sum(x.get("covered", 0) for x in deployments),
                               wrong=sum(x.get("invalid", 0) for x in deployments))
    for seed, _ in SEEDS:
        stats[str(seed)] = dict(caps=Counter(r["bound"] for r in data if r["seed"] == seed),
                                overflow=sum(r["overflow"] for r in data if r["seed"] == seed))
    for prices, e, budget in product(PRICES, ("0", "1/4"), range(6)):
        group = [r for r in rows if (r["repeat_price"], r["new_price"]) == prices
                 and r["error"] == e and r["budget"] == budget]
        means = {key: sum(r[key]/r["tasks"] for r in group)/len(group)
                 for key in ("stop", "repeat", "new", "optimum", "greedy")
                 if group and all(r[key] is not None for r in group)}
        stats["groups"].append(dict(prices=prices, error=e, budget=budget,
                                    decisions=Counter(r["label"] for r in group),
                                    beats_greedy=sum(r["optimum"] > r["greedy"] for r in group),
                                    mean_fraction=means))
    return stats


def save_rows(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    data, scores = [], []
    for rec in panels():
        cal = calibrate(rec["pairs"], H, risk=RISK)
        rec.update(bound=cal.bound, counts=cal.disagreements, overflow=sum(rec["stream"]) > cal.bound,
                   arms=[])
        for e in (Fraction(0), Fraction(1, 4)):
            local = []
            try:
                arm = check_panel(rec, e, local)
            except Inconsistent as exc:
                assert rec["overflow"]
                rec["failure"] = f"Inconsistent: {exc}"
                break
            except DiscoveryLimit as exc:
                rec["failure"] = f"DiscoveryLimit: {exc}"
                break
            scores.extend(local)
            rec["arms"].append(arm)
        data.append(rec)
    save_rows(out/"scores.tsv", scores)
    payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    (out/"audit.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    (out/"summary.json").write_text(json.dumps(summarize(data, scores), sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    start = time.perf_counter()
    run(Path(sys.argv[1]))
    print(f"wall seconds {time.perf_counter()-start:.3f}")
    print("peak RSS KiB (Linux)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
