"""Recompute summary metrics from raw observations, including all abstentions."""
import hashlib
from pathlib import Path
import json, sys
from native import SEEDS


def load(p):
    return json.loads(p.read_text())


def nested(rows):
    events=[event for x in rows for event in x[12]]
    return dict(n=len(rows), exact_form=sum(x[4] for x in rows), back_form=sum(x[5] for x in rows),
                one_step_coverage=sum(x[10] for x in rows),
                missing_without_thirds=sum(x[11] is False for x in rows),
                native_at_1e_minus10=sum(x[8]<=1e-10 for x in rows),
                native_at_1e_minus3=sum(x[8]<=1e-3 for x in rows),
                max_native_difference=max(x[8] for x in rows),
                max_vs_reference=max(x[7] for x in rows),
                round_trip_at_1e_minus10=sum(x[9]<=1e-10 for x in rows),
                max_round_trip_difference=max(x[9] for x in rows),
                action_trees=sum(bool(x[12]) for x in rows), events=len(events),
                present=sum(e[1] for e in events), correct_polarity=sum(e[2] for e in events),
                max_argument_difference=max((max(e[3:]) for e in events),default=None))


def stress(rows):
    return dict(n=len(rows), native_disagreement=sum(x[9]!=x[10] for x in rows),
                learned_disagreement=sum(x[9]!=x[11] for x in rows),
                snapped_disagreement=sum(x[9]!=x[13] for x in rows),
                accepted=sum(1-x[12] for x in rows),
                accepted_error=sum(x[9]!=x[11] and not x[12] for x in rows))


def summary(root):
    rows, near, pairs, null, threshold_null=[], [], [], [], []
    stages={}
    for seed in SEEDS:
        src=root/"frozen"/f"fit_{seed}.json"
        fits=load(src)
        r=load(root/"results"/f"test_{seed}.json")
        if hashlib.sha256(src.read_bytes()).hexdigest()!=r["fit_sha256"]:
            raise ValueError("wrong fit")
        rows.extend(r["rows"])
        near.extend(load(root/"results"/f"boundary_{seed}.json")["rows"])
        pairs.extend(r["conflict"]["paired"])
        null.extend(op["pass_gate"] for t in fits["null"] for arm in t.values() for op in arm.values())
        threshold_null.extend(fits["density_null"])
        stages[seed]={s:fits["runs"]["full"][s]["stages"] for s in ("A","B")}
        if seed==SEEDS[0]:
            ref=r["conflict"]
        if ref["grid"]!=r["conflict"]["grid"]:
            raise ValueError("inconsistent grid")
        if len(fits["chart"]["keys"])!=5 or fits["density_cut"]!="9/20":
            raise ValueError("check correspondence to Lean")
    grid=[v for rr in ref["grid"] for v in rr]
    return dict(all=nested(rows),
                strata={f"{side}_{d}":nested([r for r in rows if r[0]==side and (d==0 or r[1]==d)])
                        for side in ("A","B") for d in (0,2,4,6)},
                holdout_by_seed={s:nested([r for r in load(root/"results"/f"test_{s}.json")["rows"]])
                                 for s in SEEDS},
                null=dict(accepted=sum(null),tested=len(null),
                          consistent_cuts=sum(x is not None for x in threshold_null),cut_tests=len(threshold_null)),
                grid=dict(ordered=len(grid),agreement=sum(a==b==c for a,b,c in grid),
                          best_one_key_wrong_unordered=ref["best_key_errors"]),
                contexts=dict(n=len(pairs), raw_mismatches=sum(x[1]!=x[2] for x in pairs),
                              grid_mismatches=sum(x[3]!=x[4] for x in pairs),
                              quantization_mismatches=sum(x[1]!=x[4] for x in pairs)),
                boundary=stress(near),
                by_offset={m:stress([x for x in near if abs(x[1])==m]) for m in sorted({abs(x[1]) for x in near})},
                programs=stages)


if __name__=="__main__":
    print(json.dumps(summary(Path(sys.argv[1])),indent=2,sort_keys=True))
