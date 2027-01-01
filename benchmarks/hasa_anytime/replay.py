"""Two small paired experiments. Outputs in this directory. No network or training."""
from dataclasses import asdict
from pathlib import Path
import csv
import json

import numpy as np

from san.hasa import (
    DataTypeSpec, ExperimentCalendar, ExperimentalDirectionHead, MissionSpec,
    ModelDiagnosticsForExperiment, PillarProposal, StableRelease, Tier0Gatekeeper,
    score_trajectory,
)
from san.hasa.experimental_direction import LATENT_FAILURE_AXES

OUT = Path(__file__).resolve().parent
SEEDS = range(78001, 78017)
DAYS = 14
PREC = {"a": 2., "b": 2., "slow": 15.}
BATCH = {"a": (1, 1), "b": (1, 2), "slow": (2, 12)}  # cost, days
COEFF = {"zero": (0., 0.), "p1": (.45, 0.), "p2": (.59, 0.),
         "p3": (.60, .06), "p4": (.60, .12), "p5": (.60, .18)}
TARGET, TAIL = .05, .075  # absolute error divided by two
N_WORLDS, N_SCORE = 512, 2048


def rng(seed, stream):
    return np.random.default_rng([seed, stream])


def make_head(done=()):
    specs = [DataTypeSpec(n, "scalar", "synthetic", "unit", price, cycle_days=days,
                          max_units_per_wave=1, half_saturation=1., snr_per_unit=PREC[n],
                          diagnostic_affinities={"representation_ceiling": 1.0})
             for n, (price, days) in BATCH.items()]
    return ExperimentalDirectionHead(
        [s for s in specs if s.name not in done],
        current_data_sources=[DataTypeSpec(**{**vars(s), "current_coverage": 1.})
                              for s in specs if s.name in done],
        target_operator=np.eye(len(LATENT_FAILURE_AXES))[0],
        objective_mode="goal_variance_reduction")


def schedules():
    diag = ModelDiagnosticsForExperiment(1, 0, 0)
    end = make_head().plan_with_budget(diag, 2)
    plans = {"terminal": [(BATCH[a.name][1], a.name) for a in end.allocations]}
    for name, slots in (("serial", 1), ("parallel", 2)):
        done, time, money = [], 0., 2.
        while money and time < DAYS:
            head = make_head([n for _, n in done])
            chosen = ExperimentCalendar(DAYS - time, slots).plan(head, diag, money)
            if not chosen.launches:
                break
            done.extend((time + j.days, j.name) for j in chosen.launches)
            time = max(t for t, _ in done)
            money -= chosen.cost_usd
        plans[name] = sorted(done)
    assert all(sum(BATCH[n][0] for _, n in jobs) == 2 for jobs in plans.values())
    return plans


def metrics(points, target):
    traj = score_trajectory(points, horizon_days=DAYS, target=target)
    return dict(**asdict(traj), sustained=int(traj.sustained_entry_day is not None),
                risks="|".join(f"{d:g}={v:.9g}" for d, v in points))


def planning(seed, plans):
    theta = rng(seed, 0).normal(size=N_WORLDS)
    noise = {n: rng(seed, i).normal(size=N_WORLDS) for i, n in enumerate(PREC, 1)}
    for case, actual in (("calibrated", PREC), ("overrated_fast", {**PREC, "a": .25, "b": .25})):
        obs = {n: theta + noise[n] / np.sqrt(actual[n]) for n in noise}
        for arm, jobs in plans.items():
            points = [(0, np.mean(theta**2))]
            num, den = np.zeros_like(theta), 1.
            for day, n in jobs:
                num += PREC[n] * obs[n]
                den += PREC[n]
                points.append((day, np.mean((theta - num/den)**2)))
            yield dict(seed=seed, case=case, arm=arm, **metrics(points, .27),
                       choices="|".join(n for _, n in jobs), money=2, assignments=len(jobs))


def data(seed, stream, n, case="aligned"):
    gen = rng(seed, stream)
    x, z = gen.choice([-1., 1.], (2, n))
    y = .6*x + (0. if case == "shifted" else .18)*z + gen.uniform(-.04, .04, n)
    if case == "permuted":
        y = gen.permutation(y)
    return x, z, y


def predict(k, d):
    u, v = COEFF[k]
    return u*d[0] + v*d[1]


def losses(k, d):
    return np.abs(d[2] - predict(k, d)) / 2


def verdicts(seed):
    # Fixed catalogue and predictions. No knowledge of audit or assessment.
    screen, confirm = data(seed, 10, 512), data(seed, 11, 512)
    gate = Tier0Gatekeeper(MissionSpec("toy", "MAE", catastrophic_threshold=2*TAIL),
                           confirm[2], y_screen=screen[2])
    out = []
    for i, k in enumerate(list(COEFF)[1:], 1):
        prop = PillarProposal(k, "2A_symbolic_asa", predict(k, screen), predict(k, confirm),
                              n_params=2)
        out.append(gate.evaluate_and_gate(prop, cycle_idx=i))
    return out


def decide(seed, case, n, candidates, bounded=False):
    r = StableRelease("zero", target=TARGET, catastrophic=TAIL)
    point = StableRelease("zero", target=TARGET, catastrophic=TAIL, policy="point")
    paths = {a: [(0, "zero")] for a in ("tier0", "point", "stable")}
    reasons, groups = [], 0
    for i, ev in enumerate(candidates):
        if not ev.accepted:
            reasons.append("tier0_veto")
            continue
        day, k = 1 + 2*i, ev.proposal_name
        paths["tier0"].append((day, k))
        # Reverse triangle inequality for absolute error on +/-1 features.
        # Round outward for floating point subtraction.
        bound = (sum(abs(a-b) for a, b in zip(COEFF[k], COEFF[r.live]))/2 + 1e-12
                 if bounded else 1.)
        r.begin(ev, against=r.live, paired_bound=bound)
        point.begin(ev, against=point.live)
        audit = data(seed, 20+i, n, case)
        groups += n
        new = losses(k, audit)
        ids = [f"{i}-{j}" for j in range(n)]
        point.review(candidate=k, against=point.live, group_ids=ids,
                     incumbent_loss=losses(point.live, audit), candidate_loss=new)
        paths["point"].append((day, point.live))
        point.close()
        decision = r.review(candidate=k, against=r.live, group_ids=ids,
                            incumbent_loss=losses(r.live, audit), candidate_loss=new)
        reasons.append(decision.reason)
        paths["stable"].append((day, r.live))
        r.close()  # precommitted single batch per challenge in this pilot
    return paths, reasons, groups


def releasing(seed, bounded=False):
    candidates = verdicts(seed)
    for case, n in (("aligned", 256), ("shifted", 256), ("tiny", 8), ("permuted", 256)):
        paths, reasons, groups = decide(seed, case, n, candidates, bounded)
        # One common held-out panel per case. It is never sent back into decide().
        score = data(seed, 60, N_SCORE, case)
        for arm, path in paths.items():
            risks = [(t, losses(k, score)) for t, k in path]
            points = [(t, float(l.mean())) for t, l in risks]
            tail = score_trajectory([(t, float(np.mean(l >= TAIL))) for t, l in risks],
                                    horizon_days=DAYS, target=0.)
            yield dict(seed=seed, case=case, arm=arm, **metrics(points, TARGET),
                       choices="|".join(k for _, k in path),
                       releases=sum(a[1] != b[1] for a, b in zip(path, path[1:])),
                       accepted=len(path)-1, audit_groups=0 if arm == "tier0" else groups,
                       tail_days=tail.loss_days, terminal_tail=tail.terminal_loss,
                       decisions="|".join(reasons) if arm == "stable" else "")


def write_table(path, rows, sep=","):
    with (OUT / path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=sep, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def aggregate(kind, rows):
    base = "terminal" if kind == "plan" else "tier0"
    for case, arm in sorted(set((x["case"], x["arm"]) for x in rows)):
        group = [r for r in rows if r["case"] == case and r["arm"] == arm]
        ref = {r["seed"]: r for r in rows if r["case"] == case and r["arm"] == base}
        delta = np.array([x["loss_days"] - ref[x["seed"]]["loss_days"] for x in group])
        agg = dict(track=kind, case=case, arm=arm, seeds=len(group),
                   lower_area=int(sum(delta < -1e-12)), higher_area=int(sum(delta > 1e-12)),
                   paired_area_delta=round(float(delta.mean()), 7))
        for key in ("loss_days", "days_above_target", "first_entry_day", "sustained_entry_day",
                    "sustained", "relapses", "terminal_loss", "total_variation",
                    "releases", "tail_days", "terminal_tail", "audit_groups"):
            values = [x[key] for x in group if x.get(key) is not None]
            agg[key] = round(float(np.mean(values)), 7) if values else None
        yield agg


def main():
    plans = schedules()
    summary = []
    for kind, run in (("plan", lambda seed: planning(seed, plans)), ("release", releasing)):
        rows = [row for seed in SEEDS for row in run(seed)]
        write_table(kind + ".csv", rows)
        summary.extend(aggregate(kind, rows))
    write_table("LEADERBOARD.tsv", summary, "\t")
    config = dict(seeds=list(SEEDS), numpy=np.__version__, scheduled=plans, days=DAYS,
                  precision=PREC, worlds=N_WORLDS, held_out=N_SCORE, coefficients=COEFF,
                  normalized_target=TARGET, normalized_catastrophic=TAIL)
    (OUT / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
