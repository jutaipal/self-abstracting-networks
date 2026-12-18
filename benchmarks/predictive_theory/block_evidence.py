#!/usr/bin/env python3
"""PT004: independent blocks, paired-loss uncertainty and replicate identity."""
from rank_geometry import *
from scipy.stats import t
def verify_replicates(seed,replicates):
    rng=np.random.default_rng(seed);rows=[]
    # fixed prediction error sqrt(0.4), per-replicate noise SD one
    for rho in (0.,.3,.8):
        u,v=rng.normal(size=(2,replicates,128));a=u;b=rho*u+np.sqrt(1-rho**2)*v
        y1=np.sqrt(.4)+a;y2=np.sqrt(.4)+b
        pair=y1*y2;mean=(y1+y2)/2
        assert np.allclose(pair,mean**2-(y1-y2)**2/4,atol=1e-12)
        # fixed second prediction .1; cross risk correction cancels in comparison
        assert np.allclose(pair-(y1-.1)*(y2-.1),mean**2-(mean-.1)**2,atol=1e-12)
        rows.append(dict(rho=rho,true_risk=.4,cross_theory=.4+rho,cross_mean=float(pair.mean()),
                         naive_mean=float(np.mean(mean**2)),noise_gap=float(np.mean((y1-y2)**2/4))))
    return rows
def block_trials(seed,replicates):
    rng=np.random.default_rng(seed);B=16;M=32;out=[]
    for rho in (0.,.1,.5,.9):
        # Same standard-normal draws across alternative true gains.
        common=rng.normal(size=(replicates,B,1));individual=rng.normal(size=(replicates,B,M))
        z=np.sqrt(rho)*common+np.sqrt(1-rho)*individual
        for gain in (0.,.1,.25,.5):
            v=gain+z;bm=v.mean(2);m=bm.mean(1)
            row_se=v.reshape(replicates,-1).std(1,ddof=1)/np.sqrt(B*M)
            block_se=bm.std(1,ddof=1)/np.sqrt(B)
            # Gaussian block means independent, hence exact one-sided t
            # test for a single fixed contrast, not a repeated adaptive test.
            for label,se,crit in [('naive_rows',row_se,t.ppf(.95,B*M-1)),('independent_blocks',block_se,t.ppf(.95,B-1))]:
                passed=m>crit*se
                out.append(dict(rho=rho,true_gain=gain,method=label,replicates=replicates,
                                accept_rate=float(passed.mean()),mean_se=float(se.mean()),
                                exact_se=float(np.sqrt((1+(M-1)*rho)/(B*M))),
                                effective_n=float(B*M/(1+(M-1)*rho)),blocks=B,rows_per_block=M))
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=73501);p.add_argument('--replicates',type=int,default=8000);p.add_argument('--out',type=Path,default=Path('block_results'));a=p.parse_args()
    write_rows(a.out/'replicate_risk.tsv',verify_replicates(a.seed,a.replicates))
    write_rows(a.out/'block_tests.tsv',block_trials(a.seed+1,a.replicates))
    (a.out/'manifest.json').write_text(json.dumps(dict(seed=a.seed,replicates=a.replicates,blocks=16,rows_per_block=32,icc=[0,.1,.5,.9],nominal_alpha=.05,description='One fixed Gaussian paired-loss contrast; not competitive leaderboard data or multiple testing.'),indent=2)+'\n')
if __name__=='__main__':main()
