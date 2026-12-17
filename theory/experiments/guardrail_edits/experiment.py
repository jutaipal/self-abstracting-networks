"""Reversible boundary edits with independently confirmed counterexamples.
Known variant and candidate-predicate language, deliberately imperfect old anchor.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np
from scipy.stats import norm
import csv
from pathlib import Path
D=24; K=8; N=6000; SEEDS=range(79200,79220); SIGMA=1.; LEVEL=3.; S=1.; ALPHA=.04
OLD=np.arange(D)<12
CORE=np.arange(3)
EDIT=np.arange(3,D)
CHIP=[5,10]; BUFF=[14,20]; POLISH=[7,11]; FRAGMENT=[4,9]

def sample(rng,p,prob,a,b,h,n=N):
    g=rng.choice(D,n,p=p); x=2*(rng.random((n,K))<prob[g])-1.
    return g,x,a[g]+b[g]*x[:,h]+rng.normal(0,SIGMA,n)

def estimates(data):
    g,x,y=data; bet=[]; var=[]
    for j in range(D):
        ix=g==j; F=np.column_stack([np.ones(ix.sum()),x[ix]])
        G=F.T@F
        if np.linalg.matrix_rank(G)<K+1:
            bet.append(np.zeros(K+1));var.append(np.full(K+1,np.inf));continue
        V=np.linalg.inv(G); bet.append(V@F.T@y[ix]); var.append(SIGMA**2*np.diag(V))
    return np.array(bet),np.array(var)

def reference(beta,var,indices,col):
    w=1/var[indices,col]; return np.dot(w,beta[indices,col])/w.sum(),1/w.sum()

def fit(data,h,mask,offset,interaction,lam=0.):
    g,x,y=data; z=x[:,h] if h>=0 else np.zeros(len(g));
    F=np.column_stack([mask[g],z]+[(g==j) for j in offset]+[(g==j)*z for j in interaction]);
    pen=np.r_[1e-8,1e-8,np.full(len(offset)+len(interaction),max(lam,1e-8))]
    b=np.linalg.solve(F.T@F+np.diag(pen),F.T@y)
    a=b[0]*mask.astype(float); q=np.full(D,b[1]);
    a[offset]+=b[2:2+len(offset)]; q[interaction]+=b[2+len(offset):];return a,q

def predict(data,h,a,b):
    g,x,y=data; return a[g]+(b[g]*x[:,h] if h>=0 else 0)

def risk(p,prob,a,b,h,aa,bb,hh):
    # Exact expected squared error over independent Bernoulli predicates.
    m=2*prob-1; delta=aa-a; coef=np.zeros((D,K));coef[:,h]-=b
    if hh>=0:coef[:,hh]+=bb
    return np.dot(p,(delta+np.sum(coef*m,axis=1))**2+np.sum(coef**2*(1-m*m),axis=1))

def run(seed,alpha,case):
    rng=np.random.default_rng(seed); p=np.arange(1,D+1,dtype=float)**(-alpha);p/=p.sum()
    h=int(rng.integers(K)); prob=rng.uniform(.25,.75,(D,K));prob[:,(h+1)%K]=np.where(OLD,.8,.2)
    a=LEVEL*OLD.astype(float);b=np.full(D,S if case!='pure_null' else 0.)
    if case in ('edits','bad_core'):
        a[CHIP]=0;a[BUFF]=LEVEL;a[POLISH]=LEVEL/2;b[FRAGMENT]-=1.5
    if case=='bad_core':a[0]=0
    A,B,C=[sample(rng,p,prob,a,b,h) for _ in range(3)]; AB=tuple(np.concatenate([x,y]) for x,y in zip(A,B))
    ba,va=estimates(A);bc,vc=estimates(B)
    # Discover new predicate conditionally on variant; core is not needed to
    # propose h. A selects the candidate, B tests its core coefficient.
    scores=np.abs(np.sum(ba[:,1:]/va[:,1:],axis=0))/np.sqrt(np.sum(1/va[:,1:],axis=0)); k=int(np.argmax(scores))
    mu,mv=reference(bc,vc,CORE,k+1); kh=k if abs(mu)/np.sqrt(mv)>norm.isf(.01/2) else -1
    # Deliberately fixed original anchor versus A-only robust core choice.
    # Select a reference group by weighted support for compatible intercepts.
    def robust_core():
        candidates=np.flatnonzero(OLD & np.isfinite(va[:,0])); best=None
        for j in candidates:
            ok=candidates[np.abs(ba[candidates,0]-ba[j,0])<=.45]
            ok=ok[np.abs(ba[ok,k+1]-ba[j,k+1])<=.45]
            score=(len(ok),np.sum(1/va[ok,0]));
            if best is None or score>best[0]:best=(score,ok)
        return best[1]
    def edit_tests(core,corrected=True):
        # B tests simultaneous relative differences; full predicate regression
        # in every variant accounts for overlaps even if proposed h is wrong.
        cols=[0]+([kh+1] if kh>=0 else []); checks=[]
        for col in cols:
            m,v=reference(bc,vc,core,col)
            for j in np.setdiff1d(np.arange(D),core):
                if not np.isfinite(vc[j,col]):continue
                target=m*(float(OLD[j]) if col==0 else 1.)
                se=np.sqrt(vc[j,col]+v*(float(OLD[j]) if col==0 else 1.))
                pv=2*norm.sf(abs(bc[j,col]-target)/se)
                checks.append((j,col,pv))
        cutoff=ALPHA/(2*D) if corrected else .05
        return [j for j,col,pv in checks if col==0 and pv<cutoff],[j for j,col,pv in checks if col!=0 and pv<cutoff]
    off,inter=edit_tests(CORE); ro,ri=edit_tests(robust_core());uo,ui=edit_tests(CORE,False)
    # Ablation: edit the old boundary before accounting for the new predicate.
    # Marginal group means have a different estimand when predicate prevalence
    # varies. Use estimated group-mean SEs, not an exact conditional null test.
    g,x,y=B; means=np.array([y[g==j].mean() if (g==j).sum()>1 else 0. for j in range(D)])
    mvar=np.array([y[g==j].var(ddof=1)/(g==j).sum() if (g==j).sum()>1 else np.inf for j in range(D)])
    m,v=reference(means[:,None],mvar[:,None],CORE,0)
    early=[j for j in EDIT if np.isfinite(mvar[j]) and abs(means[j]-m*OLD[j])/np.sqrt(mvar[j]+v*OLD[j])>norm.isf(ALPHA/(4*D))]

    # Explicit graph tying: chip/buff only when an independent confidence
    # interval lies inside a prespecified equivalence band. Otherwise polish
    # with a free local amplitude. Account for all 2D candidate equivalences.
    def rewrite(core,offset,interaction):
        m,v=reference(bc,vc,core,0); mask=OLD.copy(); remain=[]; tied=0
        z=norm.isf(.01/(4*D)); margin=.60
        for j in offset:
            zero=abs(bc[j,0])+z*np.sqrt(vc[j,0])<margin
            full=abs(bc[j,0]-m)+z*np.sqrt(vc[j,0]+v)<margin
            if OLD[j] and zero:mask[j]=False;tied+=1
            elif not OLD[j] and full:mask[j]=True;tied+=1
            else:remain.append(j)
        return mask,remain,interaction,tied
    rw=rewrite(CORE,off,inter);rr=rewrite(robust_core(),ro,ri)
    models={'frozen':(OLD,[],[],0,0.),'edit_before_new':(OLD,early,[],0,0.),'outside_only':(OLD,[j for j in off if not OLD[j]],[],0,0.),'additive_confirmed':(OLD,off,inter,0,0.),'edit_confirmed':(*rw,0.),'edit_robust':(*rr,0.),'edit_uncorrected':(OLD,uo,ui,0,0.)}
    # Strong joint shrinkage control over identical intercept/slope dictionary.
    # Select ridge on B, then refit A+B; does not know which changes are true.
    allv=list(range(D)); allh=allv if kh>=0 else []
    grid=(.1,1.,10.,30.,100.,300.,1000.,3000.)
    l=min(grid,key=lambda l:np.mean((B[-1]-predict(B,kh,*fit(A,kh,OLD,allv,allh,l)))**2))
    models['joint_ridge']=(OLD,allv,allh,0,l)
    # Known true support/effects control: tie exactly correct 0/1 boundaries,
    # fit partial amplitudes and conditional splits, not true coefficients.
    oracle=(a!=0); oo=list(np.flatnonzero((a!=0)&(a!=LEVEL)));oi=list(np.flatnonzero(b!=b[0]));models['oracle']=(oracle,oo,oi,0,0.)
    true_o=set(np.flatnonzero(a!=LEVEL*OLD));true_i=set(np.flatnonzero(b!=(S if case!='pure_null' else 0.)))
    rows=[]
    for name,(mask,o,i,tied,lam) in models.items():
        hh=(h if case!='pure_null' else -1) if name=='oracle' else kh
        aa,bb=fit(AB,hh,mask,list(o),list(i),lam)
        eo=set(o)|set(np.flatnonzero(mask!=OLD));ei=set(i)
        rows.append(dict(seed=seed,alpha=alpha,case=case,method=name,risk=risk(p,prob,a,b,h,aa,bb,hh),test_mse=np.mean((C[-1]-predict(C,hh,aa,bb))**2),h_correct=int(hh==h),h_accepted=int(hh>=0),true_edits=len(eo&true_o)+len(ei&true_i),false_edits=len(eo-true_o)+len(ei-true_i),chip=sum(j in eo for j in CHIP if j in true_o),buff=sum(j in eo for j in BUFF if j in true_o),polish=sum(j in eo for j in POLISH if j in true_o),fragment=len(ei&true_i),tied=tied,core_size=len(robust_core()),core_wrong=int(np.any(a[robust_core()]!=LEVEL) or np.any(b[robust_core()]!=(S if case!='pure_null' else 0.))),params=1+int(hh>=0)+len(o)+len(i)))
    return rows

if __name__=='__main__':
    rows=[r for alpha in (0.,1.3,2.) for case in ('edits','clean','pure_null','bad_core') for seed in SEEDS for r in run(seed,alpha,case)]
    root=Path(__file__).parent
    with (root/'runs.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
    import pandas as pd
    df=pd.DataFrame(rows); s=df.groupby(['alpha','case','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(root/'summary.tsv',sep='\t');print(s.loc[1.3].round(4).to_string())
