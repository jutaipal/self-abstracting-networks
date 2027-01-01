"""Graph mismatch, structural ambiguity and code-independent exact cost check."""
from pathlib import Path
import json,sys,itertools
import numpy as np,pandas as pd
from inputs import save
def run(out):
    q=json.loads((out/'interventions.json').read_text())
    stim=np.vstack([np.eye(4),np.kron(np.eye(2),np.ones(2))])
    A=np.array(q['afferent_A']);B=np.array(q['afferent_B'])
    def maps(a,b):
        return ((stim@a)[...,None,:]*b[...,None,:,:]/np.array(q['scales'])).reshape(-1,36,4)
    base=maps(A.T,B)[0]
    strength=np.logspace(-3,-1,3)
    rng=np.random.default_rng(270651);n=1536
    g=rng.normal(size=(n,4));z=rng.normal(size=(n,36))
    scenarios=[]
    for sigma in [0,.05,.10,.20]:
        def perturb(a):
            return a[None]*np.exp(sigma*rng.normal(size=(n,*a.shape))-.5*sigma**2)
        truth=maps(perturb(A.T),perturb(B))
        clean=(truth@g[:,:,None])[:,:,0]
        obs=clean+.01*np.sqrt((clean**2).mean())*z
        for plan in q['panels']:
            if plan['condition'] is None or plan['key']=='6x6':continue
            idx=[6*q['drives'].index(k)+q['outputs'].index(l) for k in plan['drive'] for l in plan['motor']]
            te=np.setdiff1d(np.arange(36),idx)
            fit=obs[:,idx]@np.linalg.pinv(base[idx]).T
            err=(fit@base[te].T-clean[:,te])
            scenarios.append(dict(sigma=sigma,design=plan['key'],ratio=np.linalg.norm(err)/np.linalg.norm(clean[:,te]),
                          gain_error=np.linalg.norm(fit-g)/np.linalg.norm(g),
                          per_case_p95=np.quantile(np.linalg.norm(err,axis=1)/np.linalg.norm(clean[:,te],axis=1),.95)))
    # Numerical rank-only lower bound for every arbitrary subset of <= 3 locations.
    counts={str(j):int(np.linalg.matrix_rank(base[np.array(list(itertools.combinations(range(36),j)))]).max()) for j in (1,2,3)}
    # Motor-blind reciprocal check. Identify candidates on the opposite side from raw optical contacts.
    q=pd.read_csv(out/'survey.csv');q=q[q.branch.isin(['DNa10','DNp26'])]
    optic=['LPT27','LPT49'];motor=['b3L','b3R','i1L','i1R','i2L','i2R']
    hidden=[]
    for side,test in [('L','R'),('R','L')]:
        train=q[q.somaSide==side].sort_values('branch')
        pool=q[q.somaSide==test].sort_values('branch')
        for kind,idx in [('optic',optic),('motor',motor)]:
            u=train[idx].values;v=pool[idx].values
            if kind=='motor':v=v[:,[1,0,3,2,5,4]]
            # Observations are contact counts, not sensory or motor responses.
            for j in range(len(idx)):
                diff=abs(u[:,j,None]-v[None,:,j])
                correct=np.sum(np.diag(diff)<np.diag(diff[::-1]))
                hidden.append(dict(train=side,feature=idx[j],candidate=kind,reference=u[:,j],held=v[:,j],hits=int(correct)))
    save(out/'robustness.json',dict(maxrank=counts,mismatch=scenarios,opposite=hidden))
    print(pd.DataFrame(scenarios).pivot(index='sigma',columns='design',values='ratio').round(4))
    print(pd.DataFrame(hidden)[['train','feature','hits']].to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
