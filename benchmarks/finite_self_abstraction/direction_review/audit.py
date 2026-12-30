"""Independent finite tests for the pinned experimental design head.

Only synthetic observations with independent Gaussian noise. The two axes
are anonymous, activated with weight 1. No domain data or protocols.
"""
import itertools
import json
from pathlib import Path

import numpy as np
from san.hasa.experimental_direction import (
    DataTypeSpec,
    ExperimentalDirectionHead,
    LATENT_FAILURE_AXES as axes,
    ModelDiagnosticsForExperiment,
)

diag = ModelDiagnosticsForExperiment(1, 0, 0, cross_assay_gap=1)


def source(name, cost, precision, vector, existing=False, cap=1):
    return DataTypeSpec(
        name, name, "synthetic", "sample", float(cost),
        snr_per_unit=precision, half_saturation=1, current_coverage=0,
        max_units_per_wave=cap,
        diagnostic_affinities={axes[0]: vector[0], axes[5]: vector[1]},
        acquisition_kind="load_existing_dataset" if existing else "wet_lab_experiment",
        available_existing_units=cap if existing else None,
    )


def score(specs, sizes):
    # Independent scorer, standard two-dimensional prior, direct information matrix.
    precision = np.eye(2)
    for s, n in zip(specs, sizes, strict=True):
        v = np.array([s.diagnostic_affinities[axis] for axis in (axes[0], axes[5])])
        precision += n * s.snr_per_unit * np.outer(v, v)
    return 0.5 * np.log2(np.linalg.det(precision))


def exact(specs, budget):
    candidates = []
    for sizes in itertools.product(*(range(s.max_units_per_wave+1) for s in specs)):
        cost = sum(s.unit_cost_usd*n for s,n in zip(specs,sizes,strict=True))
        if cost <= budget:
            candidates.append((score(specs, sizes), sizes))
    return max(candidates)


def view(specs, budget):
    plan = ExperimentalDirectionHead(specs).plan_with_budget(diag, budget)
    count = {a.name: a.units for a in plan.allocations}
    own = tuple(count.get(s.name, 0) for s in specs)
    assert all(0 <= n <= s.max_units_per_wave for s,n in zip(specs,own,strict=True))
    assert sum(s.unit_cost_usd*n for s,n in zip(specs,own,strict=True)) <= budget
    best, best_plan = exact(specs, budget)
    bits = score(specs, own)
    assert bits <= best+1e-10
    return dict(chosen=own, reported=plan.total_expected_eig_bits, actual_EIG=bits,
                optimal_EIG=best, optimal_allocation=best_plan,
                reported_ratio=plan.wide_over_wedge_ratio)


def main():
    d = {}
    d["unit"] = view([source("A",1,1,[1,0])],1)
    d["narrow_wins"] = view([source("A",1,1,[1,0]), source("B",2,2.9,[1,0]),
                             source("C",1,.6,[0,1])],2)
    d["wide_wins"] = view([source("A",1,1,[1,0],cap=2), source("B",1,1,[0,1],cap=2)],2)
    d["load_first"] = view([source("old",2,.1,[1,0],True), source("new",2,3,[1,0])],2)
    d["not_a_fair_cap"] = view([source("A",1,1,[1,0])],4)
    d["zero_cost"] = view([source("free",0,1,[1,0],True)],0)

    # Both coordinates matter. Only the difference is scored by the end user.
    pair = [source("sum",1,1,[1,1]), source("first",1,1,[1,0])]
    t = np.array([1.,-1.])
    variances = {}
    for spec, v in zip(pair, ([1.,1.],[1.,0.]), strict=True):
        variances[spec.name] = t @ np.linalg.solve(np.eye(2)+np.outer(v,v), t)
    d["contrast"] = dict(**view(pair,1), target_variance_before=t@t,
                         target_variances_after=variances)

    h = ExperimentalDirectionHead([])
    rng = np.random.default_rng(341)
    err = []
    for _ in range(100):
        p = rng.normal(size=(4,4))
        p = p @ p.T + np.eye(4)
        cov = np.linalg.inv(p)
        v = rng.normal(size=4)
        ref = np.linalg.inv(p+np.outer(v,v))
        err.append(np.max(np.abs(h._sherman_morrison_update(cov,v,1,1.)-ref)))
    d["max_gap_inverse"] = max(err)

    rng = np.random.default_rng(45731)
    rows = ["mode,case,budget,counts,optimal_counts,achieved_bits,optimal_bits"]
    for mode in ("equal", "variable"):
        trials = []
        for j in range(200):
            costs = [1]*4 if mode == "equal" else rng.integers(1,5,4).tolist()
            specs = [source(str(k),c,rng.uniform(.4,3),rng.uniform(.15,1,2))
                     for k,c in enumerate(costs)]
            budget = 2 if mode == "equal" else 4
            r = view(specs, budget)
            trials.append(1-r["actual_EIG"]/r["optimal_EIG"])
            a,b = ("".join(map(str,r[key])) for key in ("chosen","optimal_allocation"))
            rows.append(f"{mode},{j},{budget},{a},{b},{r['actual_EIG']},{r['optimal_EIG']}")
        d[mode] = dict(suboptimal=int(sum(x>1e-10 for x in trials)),
                       mean_regret_fraction=float(np.mean(trials)),
                       max_regret_fraction=max(trials))
    Path("trials.csv").write_text("\n".join(rows)+"\n")
    print(json.dumps(d,indent=2))


if __name__ == "__main__":
    main()
