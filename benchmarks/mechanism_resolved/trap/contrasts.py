"""Compare learned signed contexts with additive screening on corrected MR-TRAP."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
from pathlib import Path
import numpy as np
import observed as R
import trap as T
from sklearn.linear_model import Ridge

def features(X,terms):
    a=np.ones((X.shape[0],len(terms)))
    for i,term in enumerate(terms):
        for j in term:
            a[:,i]*=2*X[:,j].toarray().ravel()-1
    return a

def search(X,y,mode,seed):
    rng=np.random.default_rng(seed+900)
    cnt=np.asarray(X.sum(0)).ravel()
    ok=(cnt>=8)&(cnt<=len(y)-8)
    denom=np.sqrt(np.maximum(cnt*(1-cnt/len(y)),1))
    terms=[]
    residual=y-y.mean()
    parents=[()]
    for depth,k in enumerate([8,8,8,8] if mode=='residual' else [8,12,12]):
        signs=features(X,parents)
        Z=signs*residual[:,None]
        score=np.abs((X.T@Z-cnt[:,None]*Z.mean(0))/denom[:,None])
        score[~ok]=-np.inf
        proposals={}
        # Each parent can propose a partner whose own marginal score was low.
        for i,parent in enumerate(parents):
            for j in np.argsort(-score[:,i])[:64]:
                if j in parent: continue
                term=tuple(sorted(parent+(int(j),)))
                if term not in terms:
                    proposals[term]=max(proposals.get(term,0),score[j,i])
        selected=sorted(proposals,key=proposals.get,reverse=True)[:k]
        assert len(selected)==k
        terms.extend(selected)
        A=features(X,terms)
        residual=y-Ridge(alpha=5).fit(A,y).predict(A)
        if mode=='learned':
            parents=selected
        elif mode=='static':
            # Use all pairs of the marginal shortlist as contexts at depth 2.
            from itertools import combinations
            if depth==0:
                parents=selected
            elif depth==1:
                parents=list(combinations([t[0] for t in terms[:8]],2))
        elif mode=='random':
            # Match the number of anchors and the availability of the
            # strongest marginal roots, then randomly assign higher partners.
            if depth==0:
                parents=selected
            elif depth==1:
                parents=[(selected_root[0],int(rng.choice(np.flatnonzero(ok))))
                         for selected_root in (terms[:8]+terms[:4])]
    return terms

def run(seed,n,out,rare=False,clean=False,observable=False):
    r,ids,motifs,eff,prob=T.design(seed)
    if rare:
        prob[5:9]=.01
    x,p=T.generate(r,n+4000,motifs,prob)
    X=R.matrix(x).tocsc()
    if observable:
        # Use the actual occurrence of each B, including incidental hits.
        p[:,5:9]=X[:,ids[5:9]].toarray()
    t=T.target(p,eff)
    y=t+r.normal(0,T.SIGMA,len(t))
    if clean:
        # Diagnostic oracle. Replace *only* the four rare columns by the
        # true insertion flags. No other column or response is changed.
        csr=X.tocsr()
        for j in range(5,9):
            col=X[:,ids[j]].toarray().ravel()
            assert np.all(col>=p[:,j])
            rows=np.flatnonzero(col!=p[:,j])
            if rows.size:
                csr[rows,ids[j]]=0
        csr.eliminate_zeros()
        X=csr.tocsc()
        assert np.array_equal(X[:,ids[5:9]].toarray(),p[:,5:9])
    truth2={tuple(sorted((ids[0],a))) for a in ids[1:5]}
    truth3={tuple(sorted((ids[0],ids[1],b))) for b in ids[5:9]}
    for mode in (('static','random','learned') if rare else ('residual','random','learned')):
        terms=search(X[:n].tocsc(),y[:n],mode,seed)
        A=features(X,terms)
        fit=Ridge(alpha=5).fit(A[:n],y[:n])
        pred=fit.predict(A[n:])
        # With signs s=2x-1 the third-order coefficient is -delta/2.
        # Ideal toggle of observed columns, holding other inputs fixed.
        coef=dict(zip(terms,fit.coef_))
        ratio=[coef.get(tuple(sorted((ids[0],ids[1],ids[j]))),0.)/(-eff[j]/2)
               for j in range(5,9)]
        out.writerow([seed,n,mode,len(terms),int((ids[0],) in terms),
                      len(truth2.intersection(terms)),len(truth3.intersection(terms)),
                      np.mean((pred-t[n:])**2),sum(.5<=v<=1.5 for v in ratio),
                      *ratio])
    print(seed,n,flush=True)

if __name__=='__main__':
    import sys
    clean='--clean' in sys.argv
    observable='--observable' in sys.argv
    assert not (clean and observable)
    rare=clean or observable or '--rare' in sys.argv
    path='v2_rare.tsv' if rare else 'v2_contrasts.tsv'
    if observable: path='v2_observed.tsv'
    if clean: path='v2_rare_clean.tsv'
    with open(Path(__file__).with_name(path),'w') as f:
        out=csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow('seed n mode terms root pairs triples excess signed_hits ratio1 ratio2 ratio3 ratio4'.split())
        for n in (6000,24000):
            for seed in (range(71101,71107) if rare else range(71011,71017)):
                run(seed,n,out,rare,clean,observable)
                f.flush()
