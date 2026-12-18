#!/usr/bin/env python3
"""PT003: objective-dependent fixed-rank numerical representations.

An orthogonal coefficient-estimation experiment, evaluated on genuinely new
blocks of paired Gaussian feature vectors. No data from any competition.
"""
from rank_geometry import *
from collections import defaultdict

D=48;CAP=10;SIZES=(64,256,1024)
METHODS=('level','contrast','balanced','crossrep_balanced','unweighted','full','oracle_level','oracle_contrast','oracle_balanced')
def run(seed):
    rng=np.random.default_rng(seed)
    # Equal coordinate availability in training. Geometries differ at test.
    typ=rng.permutation(np.repeat([0,1,2],[12,12,24]))
    theta=np.where(typ==0,rng.uniform(.7,1.,D),np.where(typ==1,rng.uniform(.25,.4,D),0.))*rng.choice([-1,1],D)
    sb=np.choose(typ,[1.,.10,.4])
    se=np.choose(typ,[.005,.35,.12])
    gl=sb+se;gc=2*se
    gn=.5*(gl/gl.mean()+gc/gc.mean())
    # Independent blocks, 8 pairs per block, no label leakage.
    block=rng.normal(size=(80,1,D))*np.sqrt(sb)
    x1=block+rng.normal(size=(80,8,D))*np.sqrt(se)
    x2=block+rng.normal(size=(80,8,D))*np.sqrt(se)
    e1,e2=[rng.normal(size=D) for _ in range(2)]
    rows=[]
    for n in SIZES:
        # Orthogonal n-observation OLS with sigma=3, in two independent halves.
        v=9./n;a=theta+np.sqrt(2*v)*e1;b=theta+np.sqrt(2*v)*e2;h=(a+b)/2
        # Unbiased signal-energy estimates; fixed-selection improvement
        # from retaining coefficient j is Gjj * (theta_j^2 - v).
        score=h*h-2*v
        cross=a*b-v
        for method in METHODS:
            if method=='full':chosen=np.ones(D,dtype=bool)
            else:
                w={'level':gl,'contrast':gc,'balanced':gn,'crossrep_balanced':gn,'unweighted':np.ones(D),
                   'oracle_level':gl,'oracle_contrast':gc,'oracle_balanced':gn}[method]
                q=theta**2-v if method.startswith('oracle') else cross if method=='crossrep_balanced' else score
                chosen=np.zeros(D,dtype=bool);chosen[np.argsort(-(w*q),kind='stable')[:CAP]]=True
            pred=h*chosen;err=pred-theta
            level=float((gl*err**2).sum());contrast=float((gc*err**2).sum())
            # Paired held-out block risk measured independently from the analytic
            # expectation. Blocks not rows are independent replicates.
            r1=x1@err;r2=x2@err
            bl=np.mean((r1*r1+r2*r2)/2,axis=1);bc=np.mean((r1-r2)**2,axis=1)
            rows.append(dict(seed=seed,n=n,method=method,level_risk=level,contrast_risk=contrast,
                balanced_risk=.5*(level/gl.mean()+contrast/gc.mean()),heldout_level=float(bl.mean()),heldout_contrast=float(bc.mean()),
                broad_retained=int((chosen&(typ==0)).sum()),small_retained=int((chosen&(typ==1)).sum()),null_retained=int((chosen&(typ==2)).sum()),
                active_coefficients=int(chosen.sum())))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--first',type=int,default=73301);p.add_argument('--seeds',type=int,default=120);p.add_argument('--out',type=Path,default=Path('projection_results'));a=p.parse_args()
    rows=[]
    for seed in range(a.first,a.first+a.seeds):rows+=run(seed)
    write_rows(a.out/'runs.tsv',rows)
    g=defaultdict(list)
    for r in rows:g[r['n'],r['method']].append(r)
    means=[]
    for (n,m),rr in sorted(g.items()):
        q=dict(n=n,method=m,n_seeds=len(rr))
        for key in ('level_risk','contrast_risk','balanced_risk','heldout_level','heldout_contrast','broad_retained','small_retained','null_retained','active_coefficients'):
            a1=np.array([r[key] for r in rr]);q[key]=float(a1.mean())
            if 'risk' in key:q[key+'_se']=float(a1.std(ddof=1)/np.sqrt(len(rr)))
        means.append(q)
    write_rows(a.out/'means.tsv',means)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,d=D,cap=CAP,n_train=SIZES,noise=3.,test_blocks=80,pairs_per_block=8,methods=METHODS,description='Orthogonal train design represented by sufficient statistics; true diagonal test geometry supplied equally to relevant methods; held-out correlated feature pairs.'),indent=2)+'\n')
if __name__=='__main__':main()
