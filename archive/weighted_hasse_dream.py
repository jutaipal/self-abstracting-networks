"""Weighted-set abstraction of a finite lookup predictor; no external labels during dreaming."""
import numpy as np
from itertools import combinations, product
import csv
from pathlib import Path

def run(seed, noise):
    rng=np.random.default_rng(seed)
    d=12
    X=((np.arange(2**d)[:,None]>>np.arange(d))&1).astype(float)
    # Unknown to abstraction algorithm: four randomly chosen rules of degrees 1,2,2,3.
    cols=rng.permutation(d)[:8]; rules=[]; offset=0
    for k in (1,2,2,3):
        ids=tuple(cols[offset:offset+k]); offset+=k
        rules.append((ids,tuple(rng.integers(0,2,k))))
    def membership(rule):
        ids,bits=rule
        return np.maximum(0,(X[:,ids]==bits).sum(axis=1)-len(ids)+1)
    y=sum(c*membership(r) for c,r in zip([1.2,-1.7,2.1,1.8],rules)); y=y/y.std()
    ids=rng.permutation(len(X)); mem=ids[:400]; test=ids[400:]; fit=mem[:300]; val=mem[300:]
    # Teacher stores only supported input identities and their noisy outputs.
    stored=np.zeros(len(X)); stored[mem]=y[mem]+rng.normal(0,noise,len(mem))
    # Project into inclusion graph of conjunction sets (up to three literals), plus singleton leaves.
    cand=[((),())]+[(c,b) for k in (1,2,3) for c in combinations(range(d),k) for b in product((0,1),repeat=k)]
    A=np.stack([membership(r) for r in cand],axis=1).astype(float)
    F=A[fit]; norm=np.linalg.norm(F,axis=0); active=[]; residual=stored[fit].copy(); best=None
    # Transfer weights from singleton leaves to sets; refit selected weights jointly.
    # Exact preservation on supported memories is maintained by singleton residuals.
    for step in range(1,21):
        score=np.abs(F.T@residual)/np.maximum(norm,1e-12); score[active]=-1
        active.append(int(score.argmax()))
        w=np.linalg.lstsq(F[:,active],stored[fit],rcond=None)[0]
        residual=stored[fit]-F[:,active]@w
        # validation uses only replayed memories; cost includes literals and coefficient
        cost=sum(len(cand[j][0])+1 for j in active)
        mse=np.mean((A[val][:,active]@w-stored[val])**2)
        # simple BIC-like selection, fixed noise floor to avoid numerical degeneracy
        criterion=len(val)*np.log(max(mse,1e-12))+cost*np.log(len(val))
        if best is None or criterion<best[0]: best=(criterion,active.copy(),cost)
    _,active,cost=best
    w=np.linalg.lstsq(A[mem][:,active],stored[mem],rcond=None)[0]
    prediction=A[:,active]@w
    # Reconstructed ordinary ReLU membership neurons: sum of matched literals minus k-1.
    recon=np.zeros(len(X))
    for j,v in zip(active,w):
        c,b=cand[j]; b=np.array(b); h=np.maximum(0,X[:,c]@(2*b-1)+np.sum(b==0)-len(c)+1); recon+=v*h
    assert np.allclose(recon,prediction)
    # Linear additive baseline fitted from identical stored memories.
    Z=np.column_stack([np.ones(len(X)),X]); linear=Z@np.linalg.lstsq(Z[mem],stored[mem],rcond=None)[0]
    rm=lambda p:float(np.sqrt(np.mean((p[test]-y[test])**2)))
    return dict(seed=seed,noise=noise,memoriser=rm(stored),linear=rm(linear),hasse=rm(recon),sets=len(active),literal_cost=cost,exact_rules=set(rules)==set(cand[j] for j in active),replay_rmse=float(np.sqrt(np.mean((recon[mem]-stored[mem])**2))))
if __name__=='__main__':
    rows=[run(s,n) for n in (0,.1,.3) for s in range(5)]
    with open(Path(__file__).with_name('weighted_hasse_results.tsv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t');w.writeheader();w.writerows(rows)
    for n in (0,.1,.3):
        r=[x for x in rows if x['noise']==n];print(n,{k:round(float(np.mean([x[k] for x in r])),6) for k in ('memoriser','linear','hasse','sets','literal_cost','exact_rules','replay_rmse')})
