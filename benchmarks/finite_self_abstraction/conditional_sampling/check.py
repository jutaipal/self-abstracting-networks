"""Finite tests of SAN's default causal rule backend. No data, no training."""
import itertools
import json
import numpy as np
from src.interfaces import Rule
from src.rule_ebm import CausalRuleGenerativeModel
from src.fluid_hybrid import CrystalFluidHybridModel

SEED = 303021
L = 6
X = np.array(list(itertools.product((0, 1), repeat=L)), dtype=int)

class Trace:
    """Supply one fixed path to rng.choice, logging its conditional probabilities."""
    def __init__(self, x):
        self.x = iter(x)
        self.calls = 0
        self.mass = 1.0

    def choice(self, n, p):
        assert n == 2 and abs(p.sum() - 1) < 1e-12 and min(p) >= 0
        v = next(self.x)
        self.calls += 1
        self.mass *= p[v]
        return v

def distribution(m):
    masses = []
    for x in X:
        trace = Trace(x)
        y = m.sample(1, trace)[0]
        assert np.array_equal(x, y) and trace.calls == L
        masses.append(trace.mass)
    p = np.asarray(masses)
    assert abs(p.sum() - 1) < 1e-12
    # Despite the API name, the backend returns positive negative log-likelihood bits.
    q = np.exp2(-m.log_prob_bits(X))
    assert np.allclose(p, q, atol=1e-8, rtol=1e-6)
    assert np.array_equal(m.sample(8, np.random.default_rng(SEED)),
                          m.sample(8, np.random.default_rng(SEED)))
    return p, dict(n_paths=len(p), mass_sum=float(p.sum()),
                   max_abs_gap=float(np.max(np.abs(p-q))),
                   total_variation=float(np.abs(p-q).sum()/2))

def conditionals(p):
    """Exact tiny oracle. Prefix sums cost exponential space for unrestricted histories."""
    hits = np.lib.stride_tricks.sliding_window_view(X,3,axis=1).all(axis=2)
    m = hits.sum(axis=1)
    target = (m>0)*p
    z = target.sum()
    target = target/z
    # Build all continuation masses using only this finite reference table.
    mass, good = {}, {}
    for x,w,n in zip(X,p,m):
        for j in range(L+1):
            u = tuple(x[:j])
            mass[u] = mass.get(u,0.) + w
            good[u] = good.get(u,0.) + w*int(n>0)
    h = {u:good[u]/mass[u] for u in mass}
    q_cond = np.zeros_like(p)
    q_forced = np.zeros_like(p)
    for i,x in enumerate(X):
        q_h = 1.
        q_f = np.full(L-2, 1./(L-2))
        for j,v in enumerate(x):
            u = tuple(x[:j])
            uv = u+(v,)
            step = mass[uv]/mass[u]
            q_h *= step*h[uv]/h[u] if h[u]>0 else 0.
            for start in range(L-2):
                q_f[start] *= float(v==1) if start<=j<start+3 else step
        q_cond[i],q_forced[i]=q_h,q_f.sum()
    # Forcing a run during forward decoding changes the probabilities of its antecedents.
    # The correct mixture samples the whole path conditional on each selected start.
    weights = hits.T @ p
    q_exact = (weights / weights.sum()) @ (hits.T*p/weights[:,None])
    def correct(q):
        a = q/np.maximum(m,1)
        return a/a.sum()
    def tv(q):
        assert abs(q.sum()-1) < 1e-12
        return float(np.abs(q-target).sum()/2)
    assert tv(correct(q_exact))<1e-12 and tv(q_cond)<1e-12
    return dict(event_mass=float(z),raw_expected=1/float(z),prefix_h_TV=tv(q_cond),
                forced_TV=tv(q_forced),forced_after_overlap_TV=tv(correct(q_forced)),
                exact_start_after_overlap_TV=tv(correct(q_exact)),
                exact_start_expected=float(weights.sum()/z))

def rule_tests():
    specs = [
        dict(type='ngram',ctx=[0,1],nxt=1),
        dict(type='lag_pair',lag=2,src=1,dst=0),
        dict(type='period_copy',period=2,shift=1),
        dict(type='motif_copy',period=2,shift=1,block_size=2),
        dict(type='balance_match',pairs=[(0,1)],mode='match_top'),
        dict(type='balance_match',pairs=[(0,1)],mode='force_close_near_end'),
        dict(type='context_exc',ctx=[1],guard_lag=3,guard_val=0,nxt=1),
        dict(type='run_cap',min_run=2),
        dict(type='macro_chain',macro_ctx=[1,0],gap=1,nxt=1),
        dict(type='xor_lag',lag1=1,lag2=2),
        dict(type='ema_regime',src=1,nxt=0),
    ]
    rules = [Rule(str(i),s["type"],s["type"],s) for i,s in enumerate(specs)]
    rng = np.random.default_rng(SEED)
    base = CausalRuleGenerativeModel(2,L,np.array([0.,-.65]),rules,rng.normal(size=len(rules)))
    p, stats = distribution(base)
    result = {'crystal':stats,'crystal_conditioning':conditionals(p)}
    W = rng.normal(scale=.2,size=(10,2))
    for label,threshold in [('both',None), ('selective',.8)]:
        hybrid = CrystalFluidHybridModel(base,W,np.array([.1,-.1]),1.,.25,1.,entropy_threshold=threshold)
        result[label] = distribution(hybrid)[1]
    return result

def rare_test(r):
    model = CausalRuleGenerativeModel(2,L,np.log([1-r,r]),[],np.array([]))
    p, _ = distribution(model)
    # Condition on a run of at least three ones anywhere.
    m = np.lib.stride_tricks.sliding_window_view(X,3,axis=1).all(axis=2).sum(axis=1)
    k = L-2
    prob = float(p[m>0].sum())
    target = p*(m>0)/prob
    # Choose one uniformly random start, force three ones, draw other bits iid.
    proposal = p*m/(k*r**3)
    assert abs(proposal.sum()-1) < 1e-12
    kept = proposal/np.maximum(1,m)
    corrected = kept/kept.sum()
    assert np.allclose(corrected,target,atol=1e-14,rtol=0)
    return dict(token_rate=r, event_mass=prob, raw_expected=1/prob,
                at_least_one_in_100=1-(1-prob)**100,
                forced_TV=float(np.abs(target-proposal).sum()/2),
                corrected_expected=1/float(kept.sum()),
                corrected_TV=float(np.abs(target-corrected).sum()/2))

print(json.dumps(dict(seed=SEED, length=L, checks=rule_tests(),
                      rare=[rare_test(r) for r in (.05,.2,.5)]),indent=2))

