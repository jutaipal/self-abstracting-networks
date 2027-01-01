"""Minimax design for a finite class of short-range potential perturbations."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import airy
from scipy.integrate import simpson

from compose import bind,join
from design import read,save,scales,levels,contrast,distance
from hide import save as table

RANGES = (3.,10.,30.)
BETA = .01
SEED = 20270106


def transitions(blind):
    rows = read(blind/'lines.csv')
    old = sorted({(int(r['i']),int(r['j'])) for r in rows})
    assert len(old)==7
    return old+[(1,7),(2,9)]


def shifts(edges):
    # Dimensionless Hamiltonian -d^2/dx^2 + x + beta exp(-x z0/lambda).
    # z0 is the conventional Airy length. The numbers below are proposed
    # effects, not measured couplings, forces or exclusion limits.
    plan = bind('gravity_bouncer','short_range')
    base,term = join(plan)
    registry = {'gravity_bouncer':lambda x,r,b:x,
                'short_range':lambda x,r,b:b*np.exp(-x/r)}
    ell,_,_ = scales()
    z0,hz,a = levels(ell)
    i,j = np.array(edges).T-1
    def gaps(energy):
        return hz*(energy[...,j]-energy[...,i])
    # First-order perturbation theory using exact unperturbed wavefunctions.
    x = np.linspace(0,36,16385)
    density = (airy(x[None,:]-a[:,None])[0]/airy(-a)[1][:,None])**2
    np.testing.assert_allclose(simpson(density,x=x),1.,atol=1e-10,rtol=0)
    cases = [(r,b) for r in RANGES for b in (-BETA,BETA)]
    def length_ratio(r):
        return r*1e-6/z0
    derivative = np.array([gaps(simpson(density*np.exp(-x/length_ratio(r)),x=x))
                           for r,b in cases])
    def solve(cells,r,b):
        h = 36./cells
        t = h*np.arange(1,cells)
        y = sum(registry[k](t,length_ratio(r),b) for k in (base,term))
        return eigh_tridiagonal(2/h**2+y,np.full(cells-2,-1/h**2),eigvals_only=True,
                                select='i',select_range=(0,len(a)-1),lapack_driver='stebz')
    def run(cells):
        clean = solve(cells,1.,0.)
        return clean,np.array([gaps(solve(cells,r,b)-clean) for r,b in cases])
    lo,u = run(4096)
    hi,v = run(8192)
    s = (4*v-u)/3
    unperturbed = max(abs(gaps((4*hi-lo)/3)-gaps(a)))
    assert unperturbed < 1e-5
    linear = derivative*np.array([b for r,b in cases])[:,None]
    assert np.max(abs(s-linear)) < .01*np.max(abs(s))
    f = gaps(a)
    return f,s,dict(plan=plan.to_dict(),z0_m=z0,frequency_unit_Hz=hz,
                    lines=edges,baseline_Hz=f,cases=cases,shift_Hz=s,linear_Hz=linear,
                    unperturbed_error_Hz=unperturbed,mesh_delta_Hz=float(np.max(abs(v-s))),
                    linear_delta_Hz=float(np.max(abs(s-linear))))


def design(f,s,old_count):
    # A zero-sum contrast orthogonal to f on each triple is normalised
    # to unit L1. The shifted centre divided by two is the supremum of
    # tolerable bounded per-channel error for that triple.
    synth,_ = contrast()
    triples = list(combinations(range(len(f)),3))
    W = np.zeros((len(triples),len(f)))
    for k,t in enumerate(triples):
        ix = list(t)
        w = synth(f[ix])
        W[k,ix] = w/sum(abs(w))
    diff = abs(s@W.T)/2
    assert np.max(abs(W@np.ones(len(f))))<1e-12 and np.max(abs(W@f))<1e-9
    # Largest triple residual equals minimum L-infinity error after
    # fitting the nuisance line. Independently compare with primal LP.
    for i,row in enumerate(s):
        for k,t in enumerate(triples):
            ix = list(t)
            d = distance(f[ix],row[ix],np.ones(3))
            np.testing.assert_allclose(d,diff[i,k]*2,atol=1e-7)
    def certificate(ids,k):
        # A given bad reading can be different under each of two hypotheses.
        # Enumerate their union, never optimise it separately by model.
        keep = list(combinations(ids,len(ids)-2*k))
        t = [[j for j,tri in enumerate(triples) if set(tri)<=set(part)] for part in keep]
        return np.min(np.max(diff[:,t],axis=2),axis=1)
    def choose(n,k,pool):
        records = []
        for ids in combinations(range(pool),n):
            score = certificate(ids,k)
            records.append((ids,score))
        records.sort(key=lambda r:(-min(r[1]),r[0]))
        top,limit = records[0]
        lines = list(top)
        if k==0 or n==5:
            for sub in combinations(lines,n-2*k):
                ix = list(sub)
                d = np.array([distance(f[ix],row[ix],np.ones(len(ix))) for row in s])
                if k==0:
                    np.testing.assert_allclose(d/2,limit,atol=1e-7)
                assert np.all(d/2>=limit-1e-7)
        for t in range(len(RANGES)):
            assert all(np.isfinite(score[2*t:2*t+2]).all() for _,score in records)
        single = []
        for t,r in enumerate(RANGES):
            winner,v = max(records,key=lambda rec:min(rec[1][2*t:2*t+2]))
            single.append(dict(range_um=r,ix=winner,own=min(v[2*t:2*t+2]),worst=min(v)))
        amplitude = max(records,key=lambda rec:min(np.max(abs(s[:,rec[0]]),axis=1)))
        spread = max(records,key=lambda rec:np.std(f[list(rec[0])]))
        return dict(ix=top,per_case=limit,critical_Hz=min(limit),count=len(records),
                    median_Hz=np.median([min(q) for _,q in records]),
                    single_range=single,raw_signal_ix=amplitude[0],raw_signal_Hz=min(amplitude[1]),
                    frequency_spread_ix=spread[0],frequency_spread_Hz=min(spread[1])),records
    reports = {}
    menu = []
    for pool in (old_count,len(f)):
        for n,k in ((3,0),(5,0),(5,1),(6,1),(7,1)):
            lab = f'{pool}_choose_{n}_bad_{k}'
            reports[lab],rows = choose(n,k,pool)
            for rank,(ids,values) in enumerate(rows,1):
                menu.append([lab,rank,' '.join(map(str,ids)),min(values),*values])
    # A baseline scale change or a line-independent offset is invisible.
    assert np.max(abs(W@(f*.003+1.7))) < 1e-11
    return reports,menu,W,triples


def simulate(f,s,ix,W,triples,threshold):
    # Monte Carlo is secondary to the bounded-error certificate. Select
    # feasible hypotheses by deleting at most one line per fit on five.
    rng = np.random.default_rng(SEED)
    n = 2048
    chosen = list(ix)
    groups = [[k for k,t in enumerate(triples) if set(t)<=set(part)]
              for part in combinations(chosen,4)]
    W = W[:,chosen]
    f = f[chosen]
    models = np.vstack([np.zeros(len(chosen)),s[:,chosen]])
    out = []
    for sigma in (.1,.001,threshold/4):
        noise = rng.normal(size=(n,len(ix)))*sigma
        nuisance = rng.normal(0,.3,(n,1))+rng.normal(0,.0005,(n,1))*f
        glitch = np.zeros_like(noise)
        glitch[np.arange(n),rng.integers(0,len(ix),n)] = rng.choice([-1.,1.],n)
        active = sorted(set(k for group in groups for k in group))
        mapping = np.array([[active.index(k) for k in group] for group in groups])
        for corrupted in (False,True):
            for true,signal in enumerate(models):
                sample = nuisance+noise+signal+(glitch if corrupted else 0.)
                ok = []
                for model in models:
                    residual = abs((sample-model)@W[active].T)
                    ok.append(np.min(np.max(residual[:,mapping],axis=-1),axis=1)<=3*sigma)
                ok = np.array(ok).T
                null,any_alt = ok[:,0],ok[:,1:].any(axis=1)
                counts = [sum(null & ~any_alt),sum(~null & any_alt),
                          sum(null & any_alt),sum(~null & ~any_alt),sum(ok[:,true])]
                assert sum(counts[:4])==n
                out.append([sigma,int(corrupted),true,n,*counts])
    return out


def run(blind,out):
    edges = transitions(blind)
    f,s,record = shifts(edges)
    reports,menu,W,triples = design(f,s,7)
    record['designs'] = reports
    winner = reports['9_choose_5_bad_1']
    ix = list(winner['ix'])
    record['selected'] = [edges[k] for k in ix]
    record['triple_weights'] = [dict(ix=t,w=W[j,list(t)]) for j,t in enumerate(triples)
                                if set(t)<=set(ix)]
    save(out/'proposal.json',record)
    table(out/'menus.csv','task rank indices error_limit_Hz r3neg r3pos r10neg r10pos r30neg r30pos',menu)
    table(out/'simulation.csv','sigma_Hz glitch model draws null_only alternative_only both neither true_kept',
          simulate(f,s,ix,W,triples,winner['critical_Hz']))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
