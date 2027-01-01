"""Finite controls from PLAN.md. Requires mpmath and numpy."""
from itertools import product
import json
import sys

import mpmath as mp
import numpy as np

N = 100_000
SEED = 20270101


def digits(label, guard):
    with mp.workdps(N + guard + 10):
        value = +mp.pi if label == "pi" else mp.sqrt(2)
        places = mp.nstr(value, N + guard, strip_zeros=False).split(".")[1][:N]
    assert len(places) == N and places.isdigit()
    return np.frombuffer(places.encode("ascii"), dtype=np.uint8) - ord("0")


def survival(events):
    # Tick 0 and ticks just after an event start a lifetime.
    starts = np.r_[0, np.flatnonzero(events)+1]
    counts = np.r_[0, np.cumsum(events)]
    out = []
    for k in range(1, 7):
        eligible = starts[starts+k <= len(events)]
        alive = int(np.count_nonzero(counts[eligible+k] == counts[eligible]))
        out.append(dict(ticks=k, eligible=len(eligible), alive=alive,
                        fraction=alive/len(eligible), ideal=2.0**(-k)))
    return out


def decay():
    rng = np.random.default_rng(SEED)
    streams = {}
    for name in ("pi", "sqrt2"):
        d = digits(name, 20)
        assert np.array_equal(d, digits(name, 50))
        streams[name] = d < 5
        streams[name+"_shuffle"] = rng.permutation(d) < 5
    streams["periodic"] = (np.arange(N) % 10) < 5
    result = {name: survival(y) for name, y in streams.items()}
    trials = N//2
    matches = {}
    for key in ("pi", "sqrt2"):
        target = streams[key][-trials:]
        predictors = {name: y[-trials:] for name, y in streams.items()}
        predictors["previous_digit"] = streams[key][-trials-1:-1]
        predictors["constant"] = np.ones(trials, dtype=bool)
        matches[key] = {name: int(np.count_nonzero(target == guess))
                        for name, guess in predictors.items()}
    return dict(seed=SEED, ticks=N, survival=result, trials=trials, matches=matches)


def bell():
    # For +/-1 outcomes with two binary settings each.
    pairs = list(product(range(2), repeat=2))
    signs = np.array([1, 1, 1, -1])
    local = [int(signs @ [a[x]*a[2+y] for x, y in pairs])
             for a in product((-1, 1), repeat=4)]
    assert sorted(local) == [-2]*8 + [2]*8
    z = np.diag([1., -1.])
    xop = np.array([[0., 1.], [1., 0.]])
    obs_a = (z, xop)
    obs_b = ((z+xop)/np.sqrt(2), (z-xop)/np.sqrt(2))
    state = np.array([1., 0., 0., 1.])/np.sqrt(2)
    # Mixture created by deleting the coherence, with identical single-site states.
    densities = {"entangled": np.outer(state, state), "dephased": np.diag(state**2)}
    tables = {name: [] for name in (*densities, "PR")}
    for x, y in pairs:
        for name, rho in densities.items():
            def prob(a, b):
                proj_a = (np.eye(2)+a*obs_a[x])/2
                proj_b = (np.eye(2)+b*obs_b[y])/2
                return np.trace(rho @ np.kron(proj_a, proj_b))
            tables[name].append([[prob(a,b) for b in (-1,1)] for a in (-1,1)])
        tables["PR"].append([[0.5 if a*b == (-1)**(x*y) else 0.
                              for b in (-1,1)] for a in (-1,1)])
    results = {}
    for name, table in tables.items():
        p = np.asarray(table)
        assert np.min(p) >= 0
        for axis in (1, 2):
            np.testing.assert_allclose(p.sum(axis=axis), 0.5, atol=1e-14, rtol=0)
        correl = (p * np.array([[1, -1], [-1, 1]])).sum(axis=(1, 2))
        results[name] = dict(S=float(signs @ correl), probabilities=p.tolist())
    np.testing.assert_allclose([results[k]["S"] for k in ("entangled", "dephased", "PR")],
                               [2*np.sqrt(2), np.sqrt(2), 4], atol=1e-14, rtol=0)
    return dict(local=local, tables=results)


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(N+1000)
    print(json.dumps(dict(decay=decay(), bell=bell()), indent=2, allow_nan=False))
