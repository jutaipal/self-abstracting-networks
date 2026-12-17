"""Paired contrasts for overlapping abstractions. Synthetic Gaussian experiment."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse, csv
import numpy as np
from scipy.stats import chi2

def basis(x, alpha=.01):
    n,d=x.shape
    vals,vec=np.linalg.eigh(x.T@x)
    t=(np.sqrt(n)+np.sqrt(d)+np.sqrt(2*np.log(1/alpha)))**2
    return vec[:,vals>t]

def bh(p,q=.05):
    ix=np.argsort(p); ok=np.flatnonzero(p[ix]<=q*np.arange(1,len(p)+1)/len(p))
    hit=np.zeros(len(p),bool)
    if len(ok): hit[ix[:ok[-1]+1]]=True
    return hit

def pval(x,v):
    return chi2.sf(np.sum((x@v)**2,axis=1),v.shape[1]) if v.shape[1] else np.ones(len(x))

def run(seed,d=128,counts=(1600,400,160,80)):
    rng=np.random.default_rng(seed); ng=len(counts); m=sum(counts)
    Q=np.linalg.qr(rng.normal(size=(d,3+ng)))[0]; U=Q[:,:3]
    # All contextual spans overlap each other and the common baseline in Q[:,0].
    group=np.repeat(np.arange(ng),counts)
    typ=rng.choice(4,size=m,p=[.35,.28,.27,.10]) # null, overlap, distinct, private
    lam=rng.uniform(18,55,size=m); lam[typ==0]=0
    V=Q[:,3+group].T.copy(); V[typ==1]=Q[:,0]
    private=rng.normal(size=(m,d)); private-=private@Q@Q.T
    private/=np.linalg.norm(private,axis=1,keepdims=True)
    V[typ==3]=private[typ==3]
    delta=np.sqrt(lam)[:,None]*V
    # Arbitrary matched candidate-level nuisance, not just the low-rank component.
    mu=5*rng.normal(size=(m,3))@U.T+1.5*rng.normal(size=(m,d))
    def pair():
        a=mu+rng.normal(size=(m,d)); b=mu+np.sqrt(2)*delta+rng.normal(size=(m,d))
        return (b-a)/np.sqrt(2)
    A,B,C=pair(),pair(),pair()
    D=np.vstack([A,B]); pooled=basis(D); early=basis(A)
    # An oracle common span tests the cost of deleting even the correct abstraction.
    complement=np.linalg.qr(U,mode='complete')[0][:,3:]
    scores={name:np.ones(m) for name in ['full','pooled','local','pooled_plus_residual','local_drop_common','oracle_local']}
    ranks={name:[] for name in scores}; align={name:[] for name in scores}
    for g in range(ng):
        ix=group==g; data=np.vstack([A[ix],B[ix]]); true=Q[:,[0,3+g]]
        local=basis(data)
        rest=np.linalg.qr(early,mode='complete')[0][:,early.shape[1]:]
        added=rest@basis(B[ix]@rest) if rest.shape[1] else rest
        union=np.column_stack([early,added])
        deleted=complement@basis(data@complement)
        banks={'full':np.eye(d),'pooled':pooled,'local':local,'pooled_plus_residual':union,'local_drop_common':deleted,'oracle_local':true}
        for name,v in banks.items():
            scores[name][ix]=pval(C[ix],v); ranks[name].append(v.shape[1]); align[name].append(np.linalg.norm(true.T@v,'fro')**2/2)
    # Valid per-edge omnibus p-values despite dependence of their component tests.
    for short,base in [('local_or_full','local'),('union_or_full','pooled_plus_residual')]:
        scores[short]=np.minimum(1,2*np.minimum(scores[base],scores['full']))
        ranks[short]=ranks[base]; align[short]=align[base]
    rows=[]
    # One BH family across all contexts, per method; all testing uses independent C.
    for name,p in scores.items():
        hit=bh(p); null=typ==0; fdp=np.sum(hit&null)/max(1,np.sum(hit))
        for g in range(ng):
            ix=group==g
            rows.append(dict(seed=seed,group=g,n=counts[g],method=name,rank=ranks[name][g],alignment=align[name][g],overlap_recall=hit[ix&(typ==1)].mean(),distinct_recall=hit[ix&(typ==2)].mean(),private_recall=hit[ix&(typ==3)].mean(),null_recall=hit[ix&null].mean(),global_fdp=fdp))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=6100);p.add_argument('--reps',type=int,default=20);p.add_argument('--out',default='conditional_abstraction.tsv');a=p.parse_args()
    rows=[r for s in range(a.seed,a.seed+a.reps) for r in run(s)]
    with open(a.out,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    for g in range(4):
        for name in sorted({r['method'] for r in rows}):
            z=[r for r in rows if r['group']==g and r['method']==name]
            print(g,name,*(round(np.mean([r[k] for r in z]),4) for k in ['rank','alignment','overlap_recall','distinct_recall','private_recall','global_fdp']))
