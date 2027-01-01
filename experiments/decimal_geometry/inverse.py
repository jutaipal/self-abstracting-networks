"""Finite, target-independent candidate search. Inputs are truncated decimal strings."""
from math import gcd, isqrt
from itertools import product
from functools import lru_cache
from fractions import Fraction

import numpy as np

from san.hasa.finitist_graph_mdl import FiniteAmbiguityResolver
from san.hasa.math_graph_projector import UniversalMathGraphProjector
from san.hasa.mdl_node_codec import DualAutoseedNodeRegistry

TRAIN, CHECK, TEST = 32, 16, 100
N = TRAIN + CHECK + TEST
S = 10**N
Q = S*S*10**10
BOUND = 8


def render(i):
    return f"{i // S}.{i % S:0{N}d}"


def g_sign(z):
    """Sign of g(z/Q) = sum (-z/Q)^j / (2j+1)! on [0,16]. See README."""
    assert 0 <= z <= 16*Q
    work = Q*10**12
    term = total = work
    for j in range(1, 257):
        term = term*z // (Q*(2*j)*(2*j+1))
        total += (-term if j % 2 else term)
        if term == 0:
            # Each magnitude has <5 work units of rounding error, tail <= 5.
            if abs(total) <= 5*(j+2):
                raise ArithmeticError("raise working precision before resolving this sign")
            return 1 if total > 0 else -1
    raise ArithmeticError("increase Taylor term cap")


@lru_cache(None)
def first_root_interval():
    lo, hi = 0, 16*Q
    assert g_sign(lo) == 1 and g_sign(hi) == -1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if g_sign(mid) > 0:
            lo = mid
        else:
            hi = mid
    return lo, hi


@lru_cache(None)
def crossing(d):
    """First positive zero for D = -a^2 - 4b > 0, scaled by S and truncated."""
    assert d > 0
    low, high = (isqrt(4*t*S*S//(Q*d)) for t in first_root_interval())
    if low != high:
        raise ArithmeticError("ambiguous decimal truncation")
    return low


def candidates():
    """Integer tags (0,A,B,C,sign) for polynomials and (1,a,b) for dynamics."""
    signed = range(-BOUND, BOUND+1)
    for a, b, c in product(range(BOUND+1), signed, signed):
        if gcd(a,b,c) != 1:
            continue
        if a == 0:
            if b > 0 and c < 0:
                yield (0,a,b,c,0), -c*S//b
            continue
        delta = b*b - 4*a*c
        if delta < 0:
            continue
        r = isqrt(delta*S*S)
        for sign in ((1,-1) if delta else (1,)):
            # floor(-sqrt(m)) = -ceil(sqrt(m))
            num = -b*S + (r if sign == 1 else -r-int(r*r != delta*S*S))
            if num > 0:
                yield (0,a,b,c,sign), num//(2*a)
    for a,b in product(signed, repeat=2):
        d = -a*a - 4*b
        if d > 0:
            yield (1,a,b), crossing(d)


class Catalog:
    def __init__(self):
        self.values = {key:render(y) for key,y in candidates()}
        self.resolver = FiniteAmbiguityResolver(
            lambda key:self.values[key][:2+TRAIN], list(self.values))
        self.keys = {v[:2+TRAIN] for v in self.values}

    def match(self, prefix):
        # Every trial in this pilot has one integer digit.
        assert len(prefix)==2+TRAIN and prefix[1]=='.'
        matches = self.resolver.ambiguity_set(prefix)
        direct = [k for k,v in self.values.items() if v.startswith(prefix)]
        assert matches == direct
        return matches

    def predict(self, prefix):
        matched = self.match(prefix)
        levels = {}
        for n in (0,1,2,4,8,16,TRAIN):
            pool = [k for k,v in self.values.items() if v.startswith(prefix[:2+n])]
            levels[n] = dict(programs=len(pool), different_numbers=len({self.values[k] for k in pool}))
        values = sorted({self.values[k] for k in matched})
        return dict(levels=levels, programs=matched,
                    fractional_only_programs=[k for k,v in self.values.items()
                        if v.split('.')[1].startswith(prefix[2:])],
                    poly_only=any(k[0]==0 for k in matched),
                    ode_only=any(k[0]==1 for k in matched),
                    prediction=values[0] if len(values)==1 else None)


def common_quotients(prefix):
    """Certified common regular continued-fraction prefix of a closed interval."""
    lo = Fraction(prefix)
    hi = lo + Fraction(1,10**TRAIN)
    result = []
    while lo//1 == hi//1:
        a = lo//1
        result.append(a)
        if lo == a:
            break
        lo,hi = 1/(hi-a),1/(lo-a)
    return result


def fit_index(values, n_predict):
    n = len(values)
    x = np.arange(n+n_predict, dtype=float).reshape(-1,1)/n
    r = UniversalMathGraphProjector().fit_empirical(x[:n],np.asarray(values, dtype=float))
    pred = r.graph.eval_batch(x).ravel()
    return dict(tier=r.selected_tier, law=r.math_expression,
                fit_max_error=float(max(abs(pred[:n]-values))),
                future=pred[n:].tolist())


def representations(prefix):
    digits = list(map(int,prefix[2:]))
    raw = fit_index(digits, CHECK+TEST)
    q = common_quotients(prefix)
    tail = q[1:]
    fit = fit_index(tail, 16) if len(tail)>=20 else None
    forecast = None
    if (fit and len(set(tail))==1 and fit['fit_max_error']<1e-10
            and all(abs(v-tail[0])<1e-10 for v in fit['future'])):
        # Extend only a constant tail. y = m + 1/y and x = q0 + 1/y.
        m = tail[0]
        forecast = render(((2*q[0]-m)*S+isqrt((m*m+4)*S*S))//2)
    return dict(index=raw, quotients=q, quotient_fit=fit, cf_prediction=forecast)


def codec(train, test):
    reg = DualAutoseedNodeRegistry(10).fit([list(map(int,train))],["prefix"])
    return reg.score_sequence(list(map(int,test)), "prefix")


def trajectory(program):
    """Probe a selected ODE using its power-series recurrence. No digit input here."""
    _,a,b = program
    def integrate(t):
        coef = [0.0,1.0]
        for j in range(80):
            coef.append((a*(j+1)*coef[-1]+b*coef[-2])/((j+2)*(j+1)))
        val = np.polynomial.polynomial.polyval(t,coef)
        vel = np.polynomial.polynomial.polyval(t,np.polynomial.polynomial.polyder(coef))
        return val.reshape(-1,1),vel**2
    x,y = integrate(np.linspace(0,3,96))
    xt,yt = integrate(np.linspace(3.1,6.5,101))
    result = UniversalMathGraphProjector().fit_empirical(x,y)
    pred = result.graph.eval_batch(xt).ravel()
    linear = np.polyfit(x[:,0],y,1)
    return dict(program=program, tier=result.selected_tier, law=result.math_expression,
                internal_holdout_rmse=result.holdout_rmse,
                next_arc_max_error=float(max(abs(pred-yt))),
                affine_next_arc_max_error=float(max(abs(np.polyval(linear,xt[:,0])-yt))),
                model_bits=result.graph.two_part_mdl_bits)


def geometry(x_prefix,t_prefix):
    """Conditional joint inverse on quadratic metrics with a fixed time scale."""
    domain = [(h,k) for h in range(-4,5) for k in range(1,21) if k>h*h]
    def observe(pair):
        h,k = pair
        return (render(isqrt((1+2*h+k)*S*S))[:2+TRAIN],
                render(crossing(4*(k-h*h)))[:2+TRAIN])
    resolver = FiniteAmbiguityResolver(observe,domain)
    both = resolver.ambiguity_set((x_prefix,t_prefix))
    probes = {
        "more_digits":lambda p:(isqrt((1+2*p[0]+p[1])*S*S),crossing(4*(p[1]-p[0]**2))),
        "first_axis_squared":lambda p:1,
        "second_axis_squared":lambda p:p[1],
        "opposite_diagonal_squared":lambda p:1-2*p[0]+p[1],
    }
    rows = []
    for truth in both:
        same = resolver.resolve_with_discriminating_probes(
            truth,{"more_digits":probes["more_digits"]},max_probes=1)
        tr = resolver.resolve_with_discriminating_probes(truth,probes,max_probes=1)
        rows.append(dict(simulated_truth=truth, extra_digits_survivors=same.final_ambiguity_size,
                         trace=tr.to_dict(), squared_lengths={k:fn(truth) for k,fn in probes.items()
                         if k!="more_digits"}))
    return dict(domain_size=len(domain), diagonal_only=[p for p in domain if observe(p)[0]==x_prefix],
                crossing_only=[p for p in domain if observe(p)[1]==t_prefix], both=both, branches=rows)
