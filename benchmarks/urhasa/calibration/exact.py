"""Integrate over both archive and target without simulation error."""
from fractions import Fraction as F
from itertools import product
from math import ceil, comb


def pmf(h, p):
    return [comb(h, i)*p**i*(1-p)**(h-i) for i in range(h+1)]


def tail(n, k, p):
    # Common denominator avoids repeated rational reductions.
    a, b = p.numerator, p.denominator
    return F(sum(comb(n, j)*a**j*(b-a)**(n-j) for j in range(k, n+1)), b**n)


def failure(h, m, k, p):
    """P(W > order statistic k) and expected predicted cap."""
    errors = pmf(h, p)
    disagreements = pmf(h, 2*p*(1-p))
    below, miss, mean = F(0), F(0), F(0)
    for w in range(1, h+1):
        below += disagreements[w-1]
        # W=w exceeds the rank cutoff iff at least k archive scores are <w.
        bad = tail(m, k, below)
        miss += errors[w]*bad
        mean += 1-bad
    return miss, mean


def grid():
    for h, m, p in product((5, 10, 41), (0, 4, 9, 19, 39),
                           (F(0), F(1, 100), F(1, 20), F(1, 10), F(1, 4), F(1, 2))):
        k = ceil(F(9, 10)*(m+1))
        miss, mean = failure(h, m, k, p)
        assert miss <= F(m+1-k, m+1) <= F(1, 10)
        # With no reference blocks, both rules return the full horizon.
        minimum = failure(h, m, 1, p)[0] if m else F(0)
        # Independent check via survival of the minimum of m scores.
        d = pmf(h, 2*p*(1-p))
        direct = sum(mass*(1-sum(d[w:])**m) for w, mass in enumerate(pmf(h, p)))
        assert minimum == direct and minimum >= miss
        # Correlated copies and clean-to-noisy shift both give all-zero
        # calibration disagreements, without changing the target noise.
        shifted = 1-(1-p)**h if k <= m else F(0)
        yield dict(horizon=h, blocks=m, historical_readings=2*h*m, flip=str(p), rank=k,
                   failure=float(miss), expected_bound=float(mean), minimum_failure=float(minimum),
                   shared_error_failure=float(shifted), clean_to_noisy_failure=float(shifted))


if __name__ == "__main__":
    import csv
    import sys
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    rows = list(grid())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
