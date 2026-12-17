"""Anchor-preserving quadratic neural network growth, two held-out discovery stages.
Synthetic Gaussian inputs. Not a general neural learning benchmark.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import t as student
from scipy.optimize import minimize

D=32
ALPHAS=(1.,10.,50.,200.)

def orth(rng,d,k): return np.linalg.qr(rng.normal(size=(d,k)))[0]
def unit(v): return v/max(np.linalg.norm(v),1e-12)
def draw(rng,n,a,b,amp,noise):
    x=rng.normal(size=(n,D)); f=amp*((x@a)*(x@b)-a@b)
    return x,f+rng.normal(0,noise,n),f

def train_anchor(rng,a):
    x,y,_=draw(rng,1500,a,a,1.,1.)
    # Train a single centered square neuron, spectral initialization then L-BFGS.
    mat=x.T@(x*y[:,None])/len(x); _,v=np.linalg.eigh(mat); w=v[:,-1]
    def loss(w):
        p=x@w; r=p*p-w@w-y
        return .5*np.mean(r*r),2*(x.T@(r*p)/len(x)-r.mean()*w)
    res=minimize(loss,w,jac=True,method='L-BFGS-B',options={'maxiter':120})
    w=res.x
    z,yv,_=draw(rng,300,a,a,1.,1.)
    pred=(z@w)**2-w@w
    # Independent validation, compare ablation to full response.
    gain=np.mean(yv*yv-(yv-pred)**2)
    return w,gain

def ridge(X,y,alpha):
    # Known zero population feature means; response intercept estimated on train.
    mu=y.mean(); z=y-mu; m=X.mean(0); X=X-m
    if X.shape[1]<=len(X):
        b=solve(X.T@X+alpha*np.eye(X.shape[1]),X.T@z,assume_a='pos')
    else:
        b=X.T@solve(X@X.T+alpha*np.eye(len(X)),z,assume_a='pos')
    return b,mu-m@b

class SquareGraph:
    def __init__(self, weights):
        self.W=np.array(weights); self.H=np.eye(len(weights)); self.c=np.zeros(len(weights))
    def evaluate(self,x): return ((x@self.W.T)**2-np.sum(self.W**2,axis=1))@self.H+self.c
    def append(self,a,b,c):
        self.W=np.vstack([self.W,a+b,a-b]); h=np.zeros((len(self.W),self.H.shape[1]+1)); h[:-2,:-1]=self.H; h[-2:,-1]=[.25,-.25]; self.H=h; self.c=np.r_[self.c,c]

def a_features(x,a): return (x@a)[:,None]*x-a
I,J=np.triu_indices(D)
def q_features(x):
    f=x[:,I]*x[:,J]; f[:,I==J]-=1
    f[:,I!=J]*=np.sqrt(2.) # symmetric Frobenius parameterization
    return f

def fit_ridge(x,y,xt,xc,bank,mode):
    if mode=='full': featurizers=[lambda z:q_features(z)]
    elif mode=='single': featurizers=[lambda z,a=a:a_features(z,a) for a in bank]
    elif mode=='all': featurizers=[lambda z:np.concatenate([a_features(z,a) for a in bank],axis=1)]
    else: raise ValueError(mode)
    if not featurizers or (mode=='all' and not len(bank)):
        return np.full(len(xt),y.mean()),np.full(len(xc),y.mean()),None,None,0.,0.
    k=int(len(y)*.7); best=None
    for i,f in enumerate(featurizers):
        F=f(x)
        for alpha in ALPHAS:
            b,c=ridge(F[:k],y[:k],alpha); risk=np.mean((F[k:]@b+c-y[k:])**2)
            if best is None or risk<best[0]: best=(risk,i,alpha)
    _,i,alpha=best; f=featurizers[i]; b,c=ridge(f(x),y,alpha)
    a=bank[i] if mode=='single' else None
    if a is not None:
        # Actual width expansion: two centered square neurons, with fixed old head.
        def rewrite(z):
            wp=a+b; wm=a-b
            return .25*((z@wp)**2-wp@wp-(z@wm)**2+wm@wm)+c
        p= rewrite(xt); pc=rewrite(xc)
        err=max(np.max(np.abs(p-(f(xt)@b+c))),np.max(np.abs(pc-(f(xc)@b+c))))
    else: p=f(xt)@b+c; pc=f(xc)@b+c; err=0.
    return p,pc,a,b if a is not None else None,err,c

def fit_spectral(x,y,xt,xc):
    # Unanchored low-rank quadratic regression: spectral proposal, fit amplitudes.
    k=int(.7*len(y)); best=None
    def features(z,v): return (z@v)**2-1
    def dirs(z,t):
        M=z.T@(z*(t-t.mean())[:,None])/len(z); e,v=np.linalg.eigh(M)
        return v[:,np.argsort(np.abs(e))[::-1]]
    v=dirs(x[:k],y[:k]);
    for r in (1,2,4,8):
        F=features(x,v[:,:r]);
        for alpha in ALPHAS:
            b,c=ridge(F[:k],y[:k],alpha); risk=np.mean((F[k:]@b+c-y[k:])**2)
            if best is None or risk<best[0]: best=(risk,r,alpha)
    _,r,alpha=best; v=dirs(x,y)[:,:r]; b,c=ridge(features(x,v),y,alpha)
    return features(xt,v)@b+c,features(xc,v)@b+c,None,None,0.,0.

def pval(pred,y):
    p=pred-pred.mean(); z=y-y.mean(); den=np.linalg.norm(p)*np.linalg.norm(z)
    if den<1e-12:return 1.
    corr=np.clip(p@z/den,-1+1e-12,1-1e-12)
    return student.sf(corr*np.sqrt((len(y)-2)/(1-corr*corr)),len(y)-2)

def bh(p,q=.05):
    p=np.asarray(p)
    i=np.argsort(p); good=np.flatnonzero(p[i]<=q*np.arange(1,len(p)+1)/len(p)); hit=np.zeros(len(p),bool)
    if len(good):hit[i[:good[-1]+1]]=True
    return hit

def trial(seed,n):
    rng=np.random.default_rng(seed); basis=orth(rng,D,27); old=basis[:,:3].T
    child=basis[:,3:11].T; grand=basis[:,11:19].T
    trained=[train_anchor(rng,a) for a in old]; anchors=[unit(w) for w,g in trained if g>0]
    old_align=np.mean([abs(unit(w)@a)**2 for (w,g),a in zip(trained,old)])
    recursive=list(anchors); rows=[]; graph=SquareGraph([w for w,g in trained]); probe=np.random.default_rng(seed+99999).normal(size=(256,D))
    for stage,parents,children in [(1,old,child),(2,child,grand)]:
        banks={'recursive':recursive,'fixed':anchors,'random':list(orth(rng,D,len(recursive)).T),'oracle':list(parents)}
        rec=[]
        for j in range(12):
            typ='shared' if j<8 else 'private' if j<10 else 'null'
            if typ=='shared': a=parents[j%len(parents)]; b=children[j]; amp=1.5*(1+j/3)**(-.6)
            elif typ=='private': a=unit(rng.normal(size=D)); b=unit(rng.normal(size=D)); amp=1.
            else: a=unit(rng.normal(size=D)); b=unit(rng.normal(size=D)); amp=0.
            x,y,_=draw(rng,n,a,b,amp,1.3); xc,yc,_=draw(rng,100,a,b,amp,1.3); xt,yt,ft=draw(rng,512,a,b,amp,1.3)
            fits={name:fit_ridge(x,y,xt,xc,bank,'single') for name,bank in banks.items()}
            fits['joint_bank']=fit_ridge(x,y,xt,xc,recursive,'all')
            fits['full_ridge']=fit_ridge(x,y,xt,xc,[],'full'); fits['spectral']=fit_spectral(x,y,xt,xc)
            for name,(pred,pc,ahat,bhat,err,c) in fits.items():
                rec.append(dict(seed=seed,n=n,stage=stage,task=j,type=typ,method=name,p=pval(pc,yc),risk=np.mean((pred-ft)**2),null_risk=np.mean(ft*ft),test_mse=np.mean((pred-yt)**2),anchor_alignment=old_align,bank_size=len(recursive),rewrite_error=err,child_alignment=(unit(bhat)@b)**2 if bhat is not None else np.nan,bhat=bhat,ahat=ahat,c=c))
        for method in set(r['method'] for r in rec):
            rr=[r for r in rec if r['method']==method]; hits=bh([r['p'] for r in rr])
            for r,h in zip(rr,hits):
                r['accepted']=int(h); r['gated_risk']=r['risk'] if h else r['null_risk']; r['recovered']=int(h and r['risk']<.5*r['null_risk'])
        # Actual expansion leaves all earlier heads unchanged (new output routes only).
        new=[unit(r['bhat']) for r in rec if r['method']=='recursive' and r['accepted'] and r['bhat'] is not None]
        before=graph.evaluate(probe)
        for r in rec:
            if r['method']=='recursive' and r['accepted'] and r['bhat'] is not None:
                graph.append(r['ahat'],r['bhat'],r['c'])
                target=a_features(probe,r['ahat'])@r['bhat']+r['c']
                assert np.max(np.abs(graph.evaluate(probe)[:,-1]-target))<1e-10
        err=np.max(np.abs(graph.evaluate(probe)[:,:before.shape[1]]-before))
        assert err<1e-10
        if stage==1: recursive=anchors+new
        for r in rec:
            for k in ('bhat','ahat','c'): r.pop(k)
            r['anchor_drift']=err; r['graph_width']=len(graph.W); rows.append(r)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=7200);p.add_argument('--reps',type=int,default=12);p.add_argument('--n',type=int,nargs='+',default=[96,192]);p.add_argument('--out',default='runs.tsv');a=p.parse_args()
    df=pd.DataFrame([r for n in a.n for s in range(a.seed,a.seed+a.reps) for r in trial(s,n)])
    df.to_csv(a.out,sep='\t',index=False)
    summary=df.groupby(['n','stage','method','type']).agg(n_tasks=('task','size'),accepted=('accepted','mean'),recovered=('recovered','mean'),risk=('gated_risk','mean'),raw_risk=('risk','mean'),baseline=('null_risk','mean'),child_alignment=('child_alignment','mean'),bank_size=('bank_size','mean'),anchor_alignment=('anchor_alignment','mean'),rewrite_error=('rewrite_error','max'),anchor_drift=('anchor_drift','max'),graph_width=('graph_width','mean')).reset_index()
    summary.to_csv(a.out.replace('.tsv','_summary.tsv'),sep='\t',index=False)
    print(summary.query("type=='shared'")[['n','stage','method','accepted','recovered','risk','baseline','child_alignment','bank_size']].round(4).to_string(index=False))
if __name__=='__main__':main()
