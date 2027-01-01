"""Post-selection stress tests. Extend the nuisance family and evaluate six channels."""
import json
from pathlib import Path
import sys
from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from scipy.linalg import null_space
from design import save
from hide import save as table
from propose import SEED


def build(f,lower,rows,extra):
    # Span of offset, scale and optionally a starting-state-dependent bias.
    cols = [np.ones(len(f)),f/1000.]
    if extra:
        cols.append((lower==2).astype(float))
    X = np.stack(cols,axis=1)
    # Extreme L1-normalised contrasts in the null space have minimal
    # support of at most rank+1. Verify all 4-channel sets by primal LP.
    W,active = [],[]
    for n in range(3,len(cols)+2):
        for sub in combinations(range(len(f)),n):
            t = list(sub)
            N = null_space(X[t].T)
            if N.shape[1]!=1 or np.min(abs(N))<1e-10:
                continue
            w = np.zeros(len(f))
            w[t] = N[:,0]/abs(N[:,0]).sum()
            W.append(w)
            active.append(set(t))
    W = np.array(W)
    assert np.max(abs(W@X))<1e-10
    def basis(t):
        return W[[i for i,u in enumerate(active) if u<=set(t)]]
    limits = {}
    for t in combinations(range(len(f)),4):
        ix = list(t)
        w = basis(ix)
        d = abs(rows@w.T).max(axis=1)
        x = X[ix]
        for y,expected in zip(rows[:,ix],d):
            lp = linprog([0.]*len(cols)+[1.],
                         A_ub=np.vstack([np.c_[x,-np.ones(4)],np.c_[-x,-np.ones(4)]]),
                         b_ub=np.r_[y,-y],bounds=[(None,None)]*len(cols)+[(0,None)],method='highs')
            assert lp.success,lp.message
            np.testing.assert_allclose(lp.fun,expected,atol=1e-7,rtol=1e-7)
        limits[t] = d/2.
    def score(panel):
        return np.minimum.reduce([limits[t] for t in combinations(panel,4)])
    return score,basis


def mc(f,s,lower,chosen,basis,seed=SEED+1):
    # Keep the same random draws across precision assumptions. An extra
    # nuisance omitted in the fit probes false positives under misspecification.
    rng = np.random.default_rng(seed)
    n = 2048
    models = np.vstack([np.zeros(len(f)),s])
    readings = rng.normal(size=(n,len(f)))
    x = rng.normal(0,.3,(n,1))+rng.normal(0,.0005,(n,1))*f
    bad = np.zeros_like(x)
    bad[np.arange(n),rng.choice(chosen,n)] = rng.choice([-1.,1.],n)
    # Remove one channel under each fitted explanation, trying all deletions.
    ws = np.stack([basis(t) for t in combinations(chosen,5)])
    out = []
    for sigma in (.1,.01,.003,.001):
        for mode,corruption in [('clean',0.),('bad_line',bad),('lower_bias',.04*(lower==2))]:
            stat = x + readings*sigma + corruption
            # Relative residuals depend only on differences of candidate vectors.
            residual = (stat@ws.reshape(-1,len(f)).T).reshape(n,len(ws),-1)
            effects = (models@ws.reshape(-1,len(f)).T).reshape(len(models),len(ws),-1)
            for true in range(len(models)):
                ok = np.stack([np.min(np.max(abs(residual+effects[true]-alt),axis=2),axis=1)
                               <=3*sigma for alt in effects],axis=1)
                null,non = ok[:,0],ok[:,1:].any(axis=1)
                counts = [int(np.sum(q)) for q in (null&~non,~null&non,null&non,
                                                    ~null&~non,ok[:,true])]
                assert sum(counts[:4])==n
                out.append([sigma,mode,true,n,*counts])
    return out


def stress(out):
    p = json.loads((out/'proposal.json').read_text())
    f = np.array(p['baseline_Hz'])
    lower = np.array(p['lines'])[:,0]
    s = np.array(p['shift_Hz'])
    base,W = build(f,lower,s,False)
    extra,_ = build(f,lower,s,True)
    result = {}
    for n in (7,9):
        panels = list(combinations(range(n),6))
        records = []
        for t in panels:
            clean = base(t)
            expanded = extra(t)
            assert np.all(expanded<=clean+1e-8)
            power = np.min(np.linalg.norm(s[:,t],axis=1))
            records.append(dict(indices=t,clean=min(clean),extra=min(expanded),
                                extra_each=expanded,raw_norm=power))
        best = max(records,key=lambda x:x['clean'])
        assert list(best['indices'])==p['designs'][str(n)+'_choose_6_bad_1']['ix']
        anchored = max(records,key=lambda x:x['extra'])
        raw = max(records,key=lambda x:x['raw_norm'])
        result[str(n)] = dict(original=best,adjusted=anchored,raw_amplitude=raw,all=records)
    # Test whether the jump from five to six reflects the two initial states.
    groups = {}
    for N in (5,6):
        for ix in combinations(range(9),N):
            label = str((N,int(sum(lower[list(ix)]==1))))
            if N==6:
                val = min(base(ix))
            else:
                val = min(np.min(abs(s@W(t).T))/2 for t in combinations(ix,3))
            groups.setdefault(label,[]).append(val)
    result['lower_counts'] = {k:dict(n=len(t),best=max(t),median=np.median(t)) for k,t in groups.items()}
    save(out/'stress.json',result)
    ix = result['7']['original']['indices']
    table(out/'six_simulation.csv','sigma_Hz condition model draws null_only alternative_only both neither true_kept',
          mc(f,s,lower,ix,W))


if __name__=='__main__':
    stress(Path(sys.argv[1]))
