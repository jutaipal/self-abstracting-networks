"""Independent numerical checks for gaps.py. Run from the benchmark directory."""
from itertools import combinations
from math import isclose

import numpy as np
from scipy.optimize import linprog

from gaps import Q, critical, errors, f, models, packing, panel, profile, read, shift


def lp(rows):
    x, y, e = np.array(rows, dtype=float).T
    x = (x-x.mean())/np.ptp(x)
    A = np.column_stack([np.ones(len(y)), x])
    sol = linprog([0,0,1], A_ub=np.vstack([np.c_[A,-e], np.c_[-A,-e]]),
                  b_ub=np.r_[y,-y], bounds=[(None,None), (None,None), (0,None)],
                  method="highs")
    assert sol.success, sol.message
    return sol.fun


def check():
    train = read("rabi.csv")
    for i in models:
        rows = errors(i, train)
        assert abs(lp(rows)-float(profile(rows))) < 1e-9
    assert profile([(Q(1), Q(2), Q(1)), (Q(1), Q(5), Q(2))]) == 1
    ref = {}
    for i, k in combinations(models, 2):
        vals = []
        for keep in combinations(panel, 4):
            rows = [(f[j], shift[i][j]-shift[k][j], Q(1)) for j in keep]
            vals.append(lp(rows))
            assert abs(vals[-1]-float(profile(rows))) < 1e-9
        ref[i, k] = critical(i, k, panel, 1)
        assert abs(min(vals)/2 - ref[i, k]) < 1e-9
    assert isclose(float(min(ref[0,k] for k in models[1:])), 0.009688249566089975,
                   rel_tol=1e-10)
    assert len(packing(models, ref, Q(9,1000))) == 5
    assert len(packing(models, ref, Q(7,1000))) == 7
    assert len(packing([3,5], ref, ref[3,5])) == 1
    assert len(packing([], ref, Q(0))) == 0
    print("7 historical fits, 315 panel fits and boundary checks passed")


if __name__ == "__main__":
    check()
