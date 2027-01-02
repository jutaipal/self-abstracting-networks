"""Paired regression and fresh holdout checks. See RH_REPAIR_PLAN.md."""
from pathlib import Path
import argparse
import gzip
import json
import resource
import time

import numpy as np

from helper_panel import panel, load_bank, digest, train_screen, STOP
from helper_compute import ROOT, one, signature, timed_path, evaluate, BUDGETS, COUNT
from helper_pairs import screen_pair

PATH = ROOT / "helper_repair.jsonl.gz"
CASES = {
    "regular": 949300, "masked": 949300, "null": 949300,
    "pwm": 949300, "pwm_null": 949300,
    "pair_masked": 949400, "access_masked": 949500,
    "fresh_regular": 952100, "fresh_masked": 952100,
    "fresh_null": 952100, "noise": 952100,
}


def noise_path(batch, arm):
    # The evaluator knows that the linear term is the only genuine feature.
    X, y, rare, perm, _, meta = batch
    path, idx, actions = timed_path(X[:STOP], y[:STOP], perm, meta["seed"], arm)
    trace, records = [], []
    positions = {len(path) - 1}
    for b in BUDGETS:
        positions.add(max((j for j, t in enumerate(path) if t[0] <= b * 10**6), default=-1))
    # Score the zero predictor on a missed initial deadline, as in helper_compute.
    if -1 in positions:
        from copy import copy
        cold = copy(path[0][-1])
        cold.bias_, cold.resid_std_, cold.cov_inv_ = 0., 1., np.zeros((1, 1))
    for i, (cpu, wall, rd, cand, hist, s) in enumerate(path):
        trace.append([cpu, wall, rd, cand, hist, [f.feature_id for f in s.active_features]])
    for i in sorted(positions):
        cpu, wall, rd, cand, hist, s = path[i] if i >= 0 else (0, 0, 0, 0, 0, cold)
        m = evaluate(s, X[STOP:, idx], y[STOP:], rare[STOP:])
        supports = [tuple(int(idx[j]) for j in f.indices) for f in s.active_features]
        m.update(cpu=cpu, wall=wall, rd=rd, cand=cand, history=hist, position=i,
                 dominant=int((0,) in supports), false_extra=int(any(k != (0,) for k in supports)),
                 supports=supports, widened=int(any(
                     a["params"].get("interaction_order", 1) >= 2
                     for iv in actions[:hist] for a in iv.actions)))
        records.append(m)
    decisions = [[iv.round_idx, [a["action_type"] for a in iv.actions], iv.safety_passed, iv.decision,
                  sorted({f for a in iv.actions for f in a["params"].get("failure_modes", [])})]
                 for iv in actions]
    return dict(columns=idx.tolist(), trace=trace, records=records, decisions=decisions)


def run(case, seed, bank):
    kind = case.removeprefix("fresh_")
    if case in ("pair_masked", "access_masked"):
        kind = "pwm"
    elif case == "noise":
        kind = "masked"
    X, y, rare, perm, shift, meta = panel(kind, seed, bank)
    screen = train_screen
    if case in ("pair_masked", "access_masked"):
        y = y + 7. * X[:, 0]
        meta.update(kind="pwm_masked", y_hash=digest(y))
        meta["beta"][0] = 9.
        # Exactly the two candidate-access regimes from the previous work.
        screen = screen_pair if case == "pair_masked" else lambda x, t: np.flatnonzero(perm < 12)
    elif case == "noise":
        y = 9. * X[:, 0] + np.random.default_rng([seed, 91738]).normal(size=len(X))
        shift = None
        meta.update(kind=case, beta=[9., 0., 0., 0., 0.], y_hash=digest(y))
    batch = (X, y, rare, perm, shift, meta)
    arms = ["native", "helper"]
    if case in ("fresh_masked", "noise"):
        arms.append("open")
    order = np.random.default_rng([seed, 722, list(CASES).index(case)]).permutation(arms).tolist()
    row = dict(case=case, panel=meta, arms={})
    for a in order:
        row["arms"][a] = noise_path(batch, a) if case == "noise" else one(batch, a, screen)
    assert len({tuple(d["columns"]) for d in row["arms"].values()}) == 1
    return row


def stable(row):
    if row["case"] != "noise":
        return signature(row)
    return [row["panel"], {a: [[t[2:] for t in v["trace"]], v["decisions"],
                               v["records"][-1]["pred_hash"]] for a, v in row["arms"].items()}]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("--out", type=Path, default=PATH)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    bank = load_bank(args.bank)
    if args.save:
        run("fresh_masked", 5195, bank)
        with args.out.open("xb") as fp:
            for i in range(COUNT):
                for case, start in CASES.items():
                    row = run(case, start + i, bank)
                    line = json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                    fp.write(gzip.compress(line.encode(), mtime=0))
                    fp.flush()
                print(i+1, round(time.process_time(), 3), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      flush=True)
    else:
        with gzip.open(args.out, "rt") as fp:
            for case, start in CASES.items():
                row = json.loads(next(fp))
                assert row["case"] == case and row["panel"]["seed"] == start
                assert stable(row) == stable(run(case, start, bank)), case
                print(case, "first seed replay matched")


if __name__ == "__main__":
    main()
