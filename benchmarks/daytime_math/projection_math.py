#!/usr/bin/env python3
"""CPT010: verify closed-form bias/variance trade-off in orthogonal regression."""
import numpy as np
import csv,json,argparse
from pathlib import Path
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('projection_results'));p.add_argument('--seed',type=int,default=7619);p.add_argument('--replicates',type=int,default=50000);a=p.parse_args()
 d,r,n,sigma=40,5,80,2.;var=sigma**2/n
 rng=np.random.default_rng(a.seed);err=rng.normal(0,np.sqrt(var),size=(a.replicates,d))
 # Coordinates in an orthonormal basis whose first r span the shared model.
 # The distribution of the OLS coefficient estimator is exact for fixed
 # X^T X = n I and iid Gaussian training noise.
 rows=[]
 for amp in (0.,.15,.25,.5,1.,1.5,2.):
  theta=np.zeros(d);theta[:r]=1.;theta[r]=amp
  est=theta+err
  for method,mask,theory in [('shared',np.arange(d)<r,amp**2+r*var),
    ('shared_plus_known_private',np.arange(d)<r+1,(r+1)*var),('unconstrained',np.ones(d,dtype=bool),d*var)]:
   loss=np.sum((est*mask-theta)**2,axis=1)
   rows.append(dict(amplitude=amp,method=method,theory=theory,monte_carlo=float(loss.mean()),mc_se=float(loss.std(ddof=1)/np.sqrt(len(loss)))))
  # A data-dependent selection is NOT a fixed rank-(r+1) projection.
  idx=r+np.argmax(abs(est[:,r:]),axis=1)
  pred=est.copy();pred[:,r:]=0;pred[np.arange(len(pred)),idx]=est[np.arange(len(pred)),idx]
  loss=np.sum((pred-theta)**2,axis=1)
  rows.append(dict(amplitude=amp,method='shared_plus_largest_observed_private',theory='',monte_carlo=float(loss.mean()),mc_se=float(loss.std(ddof=1)/np.sqrt(len(loss))),selected_true=float(np.mean(idx==r)) if amp else ''))
 a.out.mkdir(parents=True,exist_ok=True)
 with (a.out/'runs.tsv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)),delimiter='\t');w.writeheader();w.writerows(rows)
 (a.out/'manifest.json').write_text(json.dumps(dict(d=d,r=r,n=n,sigma=sigma,replicates=a.replicates,seed=a.seed,assumptions='fixed orthogonal train design and independent test covariance I, Gaussian coefficient noise, fixed projection for formulas'),indent=2)+'\n')
if __name__=='__main__':main()
