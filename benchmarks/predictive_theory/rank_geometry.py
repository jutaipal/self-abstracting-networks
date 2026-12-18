#!/usr/bin/env python3
"""PT001: generic two-objective rank geometry, no real domain data."""
from pathlib import Path
import argparse, csv, json, itertools
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import average_precision_score

def write_rows(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t')
        w.writeheader();w.writerows(rows)

def exact_ap(p,perm):
    """E[AP] under independent Bernoulli labels; AP=0 if all negative."""
    p=np.array(p)
    out=0.
    for bits in itertools.product((0,1),repeat=len(p)):
        z=np.array(bits);prob=np.prod(np.where(z,p,1-p));y=z[list(perm)]
        if y.sum():out+=prob*np.sum(y*np.cumsum(y)/np.arange(1,len(p)+1))/y.sum()
    return out

def verify_ap():
    rng=np.random.default_rng(8311)
    for _ in range(12):
        p=rng.uniform(.01,.99,5)
        opt=tuple(np.argsort(-p))
        scores=[exact_ap(p,q) for q in itertools.permutations(range(len(p)))]
        assert np.isclose(exact_ap(p,opt),max(scores),atol=1e-12)
    return 12

def run(seed,rho,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,int((rho+1)*100)]))
    a,b=rng.normal(size=(2,n));m=rho*a+np.sqrt(1-rho*rho)*b
    p=expit(-2.4+1.5*a)
    # Conditional positive outcomes form a common-variance shift family.
    positive=rng.random(n)<p
    y=np.where(positive,np.exp(m+rng.normal(0,.6,n)),0.)
    # Oracle rankings, not fitted models: isolated objective conflict.
    rows=[]
    for alpha in np.linspace(0,1,11):
        # Empirical ranks of oracle quantities on the unlabeled covariates;
        # same normalization for all scores. This is a descriptive Pareto
        # sweep, not held-out model selection.
        score=alpha*rankdata(p)/n+(1-alpha)*rankdata(m)/n
        rows.append(dict(seed=seed,rho=rho,n=n,alpha=float(alpha),
            positive_fraction=float(positive.mean()),
            average_precision=float(average_precision_score(positive,score)),
            spearman_positive=float(spearmanr(y[positive],score[positive]).statistic)))
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--first',type=int,default=73001);ap.add_argument('--seeds',type=int,default=12);ap.add_argument('--n',type=int,default=20000);ap.add_argument('--out',type=Path,default=Path('rank_results'));a=ap.parse_args()
    checked=verify_ap();rows=[]
    for seed in range(a.first,a.first+a.seeds):
        for rho in (-.7,0.,.7):rows+=run(seed,rho,a.n)
    write_rows(a.out/'runs.tsv',rows)
    out=[]
    for rho in (-.7,0.,.7):
        for alpha in np.linspace(0,1,11):
            r=[q for q in rows if q['rho']==rho and q['alpha']==alpha]
            out.append(dict(rho=rho,alpha=float(alpha),n_seeds=len(r),**{k:float(np.mean([q[k] for q in r])) for k in ('positive_fraction','average_precision','spearman_positive')}))
    write_rows(a.out/'means.tsv',out)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,n=a.n,correlations=[-.7,0.,.7],oracle_scores=True,ap_exhaustive_checks=checked,model='independent Bernoulli presence, continuous lognormal magnitude given presence'),indent=2)+'\n')
if __name__=='__main__':main()
