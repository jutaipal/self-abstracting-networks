"""Conditional code gaps and overlap of predictions. Run from this directory."""
import csv
from fractions import Fraction as Q
from itertools import combinations, permutations, product
import json
from math import log
from pathlib import Path

data = json.loads(Path("predictions.json").read_text(), parse_float=Q)
lines = data["lines"]
f = data["baseline_Hz"]
shift = [[Q(0)] * len(f)] + data["shift_Hz"]
models = tuple(range(len(shift)))
panel = data["panel"]


def read(path):
    with open(path) as stream:
        return [(lines.index([int(r["i"]), int(r["j"])]), Q(r["Hz"]), Q(r["dHz"]))
                for r in csv.DictReader(stream)]


def profile(rows):
    """Minimum t with |y-a-b*x| <= t*e, by interval intersection, exact on input decimals."""
    lower = Q(0)
    slopes = []
    for (x, y, e), (u, v, h) in combinations(rows, 2):
        if x == u:
            lower = max(lower, abs(y-v)/(e+h))
        else:
            slopes.append(((y-v)/(x-u), (e+h)/abs(x-u)))
    for (s, w), (p, q) in combinations(slopes, 2):
        lower = max(lower, abs(s-p)/(w+q))
    return lower


def errors(model, rows):
    return [(f[j], f[j]+shift[model][j]-y, e) for j, y, e in rows]


def fixed(model, rows):
    return max(abs(r)/e for _, r, e in errors(model, rows))


def critical(i, k, indices, bad):
    # A common transcript must agree on at least n-2*bad entries.
    assert len(indices) > 2*bad
    return min(profile([(f[j], shift[i][j]-shift[k][j], Q(1)) for j in keep])
               for keep in combinations(indices, len(indices)-2*bad)) / 2


def score_menu(train, later):
    rows = []
    for i in models:
        r = [float(y/e) for _, y, e in errors(i, train)]
        cost = sum(x*x for x in r)/(2*log(2))
        rows.append(dict(model=i, rabi_standardized=r, fixed=float(fixed(i, train)),
                         affine=float(profile(errors(i, train))),
                         residual_bits=cost, equal_id_total=3+cost,
                         default_id_total=(1 if i == 0 else 4)+cost,
                         later_standardized=[float(y/e) for _, y, e in errors(i, later)],
                         later_fixed=float(fixed(i, later))))
    return rows


def packing(active, radii, budget):
    """Largest subfamily whose members cannot share a transcript."""
    for n in range(len(active), -1, -1):
        for group in combinations(sorted(active), n):
            if all(radii[pair] > budget for pair in combinations(group, 2)):
                return group


def main():
    train, later = read("rabi.csv"), read("later.csv")
    scores = score_menu(train, later)
    radii = {(i, k): critical(i, k, panel, 1) for i, k in combinations(models, 2)}
    assert len(set(map(tuple, shift))) == len(models)
    # Reassign line identities within each Rabi campaign, retaining each (value, error).
    checks = []
    for a, b in product(permutations(train[:2]), permutations(train[2:])):
        assigned = [(t[0], r[1], r[2]) for t, r in zip(a+b, train)]
        checks.append(dict(indices=[r[0] for r in assigned],
                           best_max_error=float(min(fixed(i, assigned) for i in models))))
    gaps = []
    for e, code in product((1, 2), ("equal_id_total", "default_id_total")):
        active = [i for i in models if fixed(i, train) <= e]
        ordered = sorted(active, key=lambda i: scores[i][code])
        costs = [r[code] for r in scores]
        delta = {i: costs[i]-costs[ordered[0]] for i in active}
        for mhz in (1, 9, 15):
            radius = Q(mhz, 1000)
            g2 = min((max(delta[i], delta[k]) for i, k in combinations(active, 2)
                      if radii[i, k] > radius), default=None)
            gaps.append(dict(e=e, code=code, radius_mHz=mhz, ranking=ordered,
                             runner_up_bits=delta[ordered[1]], first_resolvable_bits=g2,
                             packing_within_one_bit=packing([i for i in active if delta[i] <= 1],
                                                           radii, radius),
                             packing_all=packing(active, radii, radius)))
    print(json.dumps(dict(scores=scores, gaps=gaps, assignments=checks,
                          critical_mHz={f"{i},{k}": float(1000*v) for (i,k),v in radii.items()}),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
