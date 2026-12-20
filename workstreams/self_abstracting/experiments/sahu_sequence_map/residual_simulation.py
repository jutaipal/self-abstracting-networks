"""R017 simulations conditional on matched features. No GPU or raw input needed after preparation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.special import expit
from scipy.stats import chi2
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
CUTOFF = chi2.ppf(.95,3)
NAMES = ['pool','full_step','half_step','hard','JS','moment']


def save(path, rows):
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def scales(u):
    q = np.einsum('ij,ij->i',u,u)
    floor = np.maximum(q,1e-16)
    return np.stack([np.zeros_like(q), np.ones_like(q), np.full_like(q,.5),
                     (q>CUTOFF).astype(float),np.maximum(0,1-1/floor),np.maximum(0,1-3/floor)],1)


def log_gain(offset, change, truth):
    # Log partition increment minus linear term, negated for improvement.
    return (np.logaddexp(0,offset)-np.logaddexp(0,offset+change)) + truth*change


def summary(v):
    return float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v)))


def real(data,out):
    b = data['discover_B']
    u = (1-expit(data['discover_pool'])) @ b
    rows = []
    for label in ['reserve','evaluate']:
        base = data[label+'_pool']
        for name,scale in zip(NAMES,scales(u[None])[0]):
            delta = (data[label+'_B'] @ u)*scale
            gain = log_gain(base,delta,1.)
            mid, se = summary(gain)
            rows.append(dict(panel=label,method=name,scale=scale,gain=mid,low=mid-1.96*se,high=mid+1.96*se))
    save(out/'retrospective.tsv', rows)


def shrink(data,out,reps,seed):
    b,t = data['discover_B'],data['reserve_B']
    z,v = data['discover_pool'],data['reserve_pool']
    theta = data['theta']
    ortho = np.cross(theta,np.eye(3)[np.argmin(abs(theta))])
    ortho *= np.linalg.norm(theta)/np.linalg.norm(ortho)
    rows = []
    cases = dict(null=0*theta,weak=.5*theta,fitted=theta,strong=2*theta,orthogonal=ortho)
    for case, truth in cases.items():
        # Common random numbers for comparisons, never independent scenario estimates.
        rng = np.random.default_rng(seed)
        p, p0, pt = expit(z+b@truth),expit(z),expit(v+t@truth)
        oracle = log_gain(v,t@truth,pt).mean()
        all_scores, all_gain = [], []
        for start in range(0,reps,64):
            n = min(64,reps-start)
            u = ((rng.random((n,len(z)))<p)-p0) @ b
            change = u @ t.T
            gain = np.zeros((n,len(NAMES)))
            weights = scales(u)
            for j in (1,2,4,5):
                gain[:,j] = log_gain(v,change*weights[:,j,None],pt).mean(1)
            gain[:,3] = weights[:,3]*gain[:,1]
            all_scores.append(u)
            all_gain.append(gain)
        u,g = np.vstack(all_scores),np.vstack(all_gain)
        weights = scales(u)
        np.savez_compressed(out/(case+'.npz'),truth=truth,u=u,gain=g,methods=NAMES)
        for j,name in enumerate(NAMES):
            mid,se = summary(g[:,j])
            diff,diff_se = summary(g[:,j]-g[:,3])
            rows.append(dict(case=case,method=name,reps=reps,truth_norm2=truth@truth,oracle=oracle,
                             active=np.mean(weights[:,j]>0),mean_weight=weights[:,j].mean(),
                             mean_gain=mid,mcse=se,vs_hard=diff,vs_hard_mcse=diff_se))
        save(out/'shrinkage.tsv',rows)
        print(case, 'mean gains per million',np.round(g.mean(0)*1e6,2),flush=True)


def fixed_power(data,out,reps,seed):
    v = data['reserve_pool']
    d = data['reserve_selected']-v
    c = np.logaddexp(0,v)-np.logaddexp(0,v+d)
    equal = brentq(lambda a: np.mean(c+expit(v+a*d)*d),0.,1.)
    rows = []
    for name,alpha in [('pool',0.),('half',.5),('selected',1.),('beyond',1.5),('equal',equal)]:
        rng = np.random.default_rng(seed)
        p = expit(v+alpha*d)
        expected = (c+p*d).mean()
        samples = []
        for start in range(0,reps,128):
            y = rng.random((min(128,reps-start),len(d))) < p
            g = c+y*d
            samples.append(np.column_stack([g.mean(1),g.std(1,ddof=1)/np.sqrt(len(d))]))
        draws = np.vstack(samples)
        np.savez_compressed(out/('fixed_'+name+'.npz'),gain=draws[:,0],se=draws[:,1])
        gain,se = draws.T
        mid,err = summary(gain)
        rows.append(dict(case=name,alpha=alpha,reps=reps,expected=expected,mean=mid,mcse=err,
                         selected_wins=np.mean(gain>0),positive95=np.mean(gain>1.96*se),
                         negative95=np.mean(gain< -1.96*se),reject=np.mean(abs(gain)>1.96*se)))
        save(out/'power.tsv',rows)
        print(name, 'expected',expected,'Pr(selected wins)',rows[-1]['selected_wins'],flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',type=Path,default=HERE/'cache_r017')
    ap.add_argument('--out',type=Path,default=HERE/'sahu_r017')
    ap.add_argument('--reps',type=int,default=1024)
    ap.add_argument('--power-reps',type=int,default=10000)
    ap.add_argument('--seed',type=int,default=9170)
    args=ap.parse_args()
    if min(args.reps,args.power_reps)<2:
        ap.error('Need at least two replicates')
    args.out.mkdir(exist_ok=True,parents=True)
    with np.load(args.cache/'r017.npz') as data:
        settings = dict(numpy=np.__version__,scipy=scipy.__version__,seed=args.seed,
                        power_seed=args.seed+1,reps=args.reps,power_reps=args.power_reps,
                        cutoff=CUTOFF,theta=data['theta'].tolist())
        (args.out/'parameters.json').write_text(json.dumps(settings,indent=2)+'\n')
        real(data,args.out)
        shrink(data,args.out,args.reps,args.seed)
        fixed_power(data,args.out,args.power_reps,args.seed+1)


if __name__=='__main__':
    main()
