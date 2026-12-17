"""Anchor-preserving rank-one -> rank-two path; unknown two-group partition.
Synthetic symmetric Gram responses, exact unit diagonal supplied to all models.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from pathlib import Path
D=24
I,J=np.triu_indices(D,1)
SEEDS=range(57100,57120)

def mat(v):
    m=np.zeros((D,D)); m[I,J]=v; m[J,I]=v; return m

def proposals(y,w):
    # The normalized weighted residual graph proposes a partition, not given truth.
    R=mat(w*(1-y)); deg=np.sum(np.abs(R),axis=1); scale=1/np.sqrt(np.maximum(deg,1e-12))
    _,U=np.linalg.eigh(scale[:,None]*R*scale[None,:]); signs=np.where(U[:,0]>=0,1.,-1.)
    return signs

def obj(t,y,w):
    pred=np.cos(t[I]-t[J]); e=pred-y; d=-w*e*np.sin(t[I]-t[J]); grad=np.zeros(D)
    np.add.at(grad,I,d); np.add.at(grad,J,-d)
    return .5*np.dot(w,e*e),grad

def angle_fit(y,w,starts):
    sols=[minimize(obj,t,jac=True,args=(y,w),method='L-BFGS-B',options={'maxiter':400,'gtol':1e-9,'ftol':1e-13}) for t in starts]
    return min(sols,key=lambda s:s.fun).x, sum(s.nfev for s in sols)

def trial(seed,alpha,rho):
    rng=np.random.default_rng(seed); group=np.ones(D); group[rng.choice(D,D//2,replace=False)]=-1
    p=np.arange(1,D+1,dtype=float)**(-alpha); w=p[I]*p[J]; w/=w.sum()
    true=np.where(group[I]==group[J],1.,rho)
    # independent observations with total information proportional to population importance;
    # clip the noise floor to avoid tiny weights having infinite variance.
    precision=400*w+1.; sd=1/np.sqrt(precision)
    ya=true+rng.normal(0,sd); yb=true+rng.normal(0,sd); yp=(ya+yb)/2
    sign=proposals(ya,precision); cross=(sign[I]!=sign[J]); pred1=1.-2*cross
    # Independently estimate the interpolation strength on split B only.
    denom=np.sum(precision[cross]); q=np.clip(np.sum(precision[cross]*(1-yb[cross]))/(2*denom),0,1) if denom else 0.
    qfull=np.clip(np.sum(precision[cross]*(1-yp[cross]))/(2*denom),0,1) if denom else 0.
    # Conditional one-sided z against q=0, conditional on A's partition.
    z=np.sum(precision[cross]*(1-yb[cross]))/np.sqrt(denom) if denom else 0.
    accept=z>2.326347874
    qconfirmed=qfull if accept else 0.
    qcompact=float(np.sum(precision*(pred1-yb)**2)<np.sum(precision*(1-yb)**2))
    # Strong conventional rank-two Gram learner with unit-diagonal by construction;
    # supplied partition start, spectral and random starts; same A+B evidence.
    Y=mat(yp)+np.eye(D); S,U=np.linalg.eigh(Y); E=U[:,-2:]*np.sqrt(np.maximum(S[-2:],0)); spectral=np.arctan2(E[:,0],E[:,1]);
    part=np.where(sign>0,0.,np.arccos(1-2*qfull))
    angles,ev=angle_fit(yp,precision,[part,spectral]+[rng.normal(0,1,D) for _ in range(3)])
    methods={'anchor':np.ones_like(true),'compact':1-2*qcompact*cross,'expanded':1-2*qfull*cross,'confirmed':1-2*qconfirmed*cross,'joint_rank2':np.cos(angles[I]-angles[J])}
    # Compare straight interpolation of rank-one factors with exact rotation,
    # for the same endpoints. Sample 101 points, checking anchors and chord.
    worst_linear=0.; worst_bridge=0.; err=0.
    for t in np.linspace(0,1,101):
        a=(1-t)+t*sign; worst_linear=max(worst_linear,np.max(np.abs(a*a-1)))
        angle=np.where(sign>0,0.,np.arccos(1-2*t)); E=np.c_[np.cos(angle),np.sin(angle)]; P=E@E.T
        worst_bridge=max(worst_bridge,np.max(np.abs(np.diag(P)-1)))
        err=max(err,np.max(np.abs(P[I,J]-(1-2*t*cross))))
    assert worst_bridge<1e-12 and err<1e-12
    rows=[]
    for name,pred in methods.items():
        rows.append(dict(seed=seed,alpha=alpha,rho=rho,method=name,risk=np.dot(w,(pred-true)**2),
                         fit=np.dot(precision,(pred-yp)**2)/precision.sum(),q=qconfirmed if name=='confirmed' else qfull if name=='expanded' else qcompact if name=='compact' else np.nan,
                         accept=int(accept),partition=max(np.mean(sign==group),np.mean(sign==-group)),anchor_linear=worst_linear,anchor_bridge=worst_bridge,chord_error=err,evals=ev if name=='joint_rank2' else 0))
    return rows

if __name__=='__main__':
    rows=[r for alpha in (0.,1.3,2.) for rho in (-1.,-.4,.4,1.) for seed in SEEDS for r in trial(seed,alpha,rho)]
    df=pd.DataFrame(rows);root=Path(__file__).parent
    df.to_csv(root/'runs.tsv',sep='\t',index=False)
    s=df.groupby(['alpha','rho','method']).agg(risk=('risk','mean'),fit=('fit','mean'),q=('q','mean'),accept=('accept','mean'),partition=('partition','mean'),anchor_linear=('anchor_linear','max'),anchor_bridge=('anchor_bridge','max'),chord_error=('chord_error','max'),evals=('evals','mean'))
    s.to_csv(root/'summary.tsv',sep='\t');print(s.round(6).to_string())
