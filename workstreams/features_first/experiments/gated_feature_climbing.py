"""Long-tailed gated features. Same candidates for all methods; independent splits."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.stats import norm,chi2
from sklearn.linear_model import lasso_path
from pathlib import Path
import argparse
P=24; A=12; Q=120; F=5*P+A+Q; E=4
TRUTH=np.arange(P)*5+np.arange(P)%4
PREV=.6/(1+np.arange(P))**1.45
BETA=1.45/(1+np.arange(P))**.10
GROUPS=[np.arange(j*5,j*5+5) for j in range(P)]+[np.array([j]) for j in range(5*P,F)]
def gen(seed,n,envs,scenario,shift=False):
 rng=np.random.default_rng(seed); rows=[]
 for e in envs:
  d=rng.normal(size=(n,P)); X=np.empty((n,F)); active=np.empty((n,P),bool)
  for j,p in enumerate(PREV):
   p=p*(0 if j>0 and e%4==j%4 else 4/3 if j>0 else 1)
   k=j%4; prob=p*np.array([[.4,.4,.2],[.6,.6,1],[.6,.7,.4],[.7,.6,.4]][k]);u=rng.random(n);a=(u<prob[0])|((u>=prob[:2].sum())&(u<prob.sum()));b=(u>=prob[0])&(u<prob.sum());g=np.column_stack([a|b,a&b,a,b,np.ones(n,bool)]);X[:,5*j:5*j+5]=d[:,j,None]*g;active[:,j]=g[:,k]
  f=(d*active)@BETA; z=rng.normal(size=(n,A)); art=.42*z.sum(1) if scenario!='iid' else np.zeros(n)
  signs=np.ones(A)*(-1 if shift else 1) if scenario=='stable_proxy' else np.where((np.arange(A)+e)%4==0,-1.,1.)*(-1 if shift else 1) if scenario=='shifting_proxy' else np.zeros(A)
  X[:,5*P:5*P+A]=z*signs+.65*rng.normal(size=(n,A));X[:,5*P+A:]=rng.normal(size=(n,Q));y=f+art+rng.normal(size=n)
  rows.append((X,y,f,active,np.full(n,e)))
 return tuple(np.concatenate(a,axis=0) for a in zip(*rows))
def suff(X,y):
 m=X.mean(0);ym=y.mean();x=X-m;z=y-ym
 return x.T@x,x.T@z,z@z,m,ym,len(y)
def slopes(X,y,env):
 bs=[];vs=[]
 for e in np.unique(env):
  x=X[env==e];z=y[env==e];x-=x.mean(0);z-=z.mean();q=(x*x).sum(0);b=np.divide(x.T@z,q,out=np.zeros(F),where=q>1e-8);v=np.divide((x*x*(z[:,None]-x*b)**2).sum(0),q*q,out=np.full(F,np.inf),where=q>1e-8);bs.append(b);vs.append(np.maximum(v,1e-15))
 return np.array(bs),np.array(vs)
def meta(b,v):
 iw=1/v;s=iw.sum(0);m=np.divide((b*iw).sum(0),s,out=np.zeros(F),where=s>0);z=m*np.sqrt(s);q=((b-m)**2*iw).sum(0);df=(iw>0).sum(0)-1;return m,z,chi2.sf(q,np.maximum(df,1)),df

def holm(p):
 out=[]
 for i,j in enumerate(np.argsort(p)):
  if p[j]>.05/(len(p)-i):break
  out.append(j)
 return np.array(out,int)
def discover(b,v,bc,vc,rep=True):
 m,z,h,df=meta(b,v);mc,zc,hc,dfc=meta(bc,vc);score=abs(z)
 if rep:score[(h<.005)|(df<1)]=-np.inf
 sel=np.array([g[np.argmax(score[g])] for g in GROUPS if np.isfinite(score[g]).any()],int);p=norm.sf(np.sign(m[sel])*zc[sel]);
 if rep:p[(hc[sel]<.005)|(dfc[sel]<1)]=1
 return sel[holm(p)]
def fit(g,h,s):return np.linalg.lstsq(g[np.ix_(s,s)],h[s],rcond=1e-9)[0] if len(s) else np.empty(0)
def path(g,h,cap=60):
 s=[];ps=[np.array([],int)];dg=np.diag(g)
 for _ in range(cap):
  if s:
   c=g[:,s];iv=np.linalg.pinv(g[np.ix_(s,s)],rcond=1e-9);r=h-c@(iv@h[s]);den=dg-(c@iv*c).sum(1)
  else:r=h;den=dg
  gain=np.divide(r*r,den,out=np.full(F,-np.inf),where=den>1e-8);gain[s]=-np.inf;j=int(np.argmax(gain));s.append(j);ps.append(np.array(s))
 return ps
def loss(st,s,w,m,ym):
 g,h,y2,vm,vym,n=st;return (y2-2*h[s]@w+w@g[np.ix_(s,s)]@w)/n+((vym-ym)-(vm[s]-m[s])@w)**2

def trial(seed,n,sc):
 X,y,_,_,env=gen(seed*101+1,n,range(E),sc);V,z,_,_,ve=gen(seed*101+2,n,range(E),sc);T,t,tf,ta,_=gen(seed*101+3,n,range(4,6),sc,True);I,i,*_=gen(seed*101+4,n,range(E),sc)
 g,h,_,m,ym,_=suff(X,y);vs=suff(V,z);XX=np.vstack([X,V]);yy=np.r_[y,z];fg,fh,_,fm,fym,_=suff(XX,yy)
 b,v=slopes(X,y,env);bc,vc=slopes(V,z,ve);fa=discover(b,v,bc,vc);fp=discover(b,v,bc,vc,False);ps=path(g,h)
 def val(s):return loss(vs,s,fit(g,h,s),m,ym)
 vst=[suff(V[ve==e],z[ve==e]) for e in range(E)]
 def worst(s):
  w=fit(g,h,s);return max(loss(st,s,w,m,ym) for st in vst)
 scale=np.sqrt(np.diag(g)/len(y));scale[scale<1e-9]=1;al,co,_=lasso_path((X-m)/scale,y-ym,alphas=np.geomspace(.3,.001,35),max_iter=3000,tol=1e-5);pred=(V-m)@(co/scale[:,None])+ym;j=np.argmin(((pred-z[:,None])**2).mean(0));fs=np.sqrt(np.diag(fg)/len(yy));fs[fs<1e-9]=1;_,co,_=lasso_path((XX-fm)/fs,yy-fym,alphas=[al[j]],max_iter=3000,tol=1e-5);lc=co[:,0]/fs;ls=np.flatnonzero(abs(lc)>1e-7)
 methods={'global_val':min(ps,key=val),'global_worst_env':min(ps,key=worst),'global_same_size':ps[min(len(fa),len(ps)-1)],'global_true_budget':ps[P],'feature_replicated':fa,'feature_pooled':fp,'oracle':TRUTH,'lasso':ls}
 for name,s in methods.items():
  w=lc[s] if name=='lasso' else fit(fg,fh,s);pr=fym+(T[:,s]-fm[s])@w;ip=fym+(I[:,s]-fm[s])@w;chosen=set(s);exact=np.array([j for j in range(P) if TRUTH[j] in chosen]);tail=ta[:,P//2:].any(1)
  yield dict(seed=seed,scenario=sc,method=name,terms=len(s),exact=len(exact),tail_exact=sum(exact>=P//2),wrong_gate=sum(j<5*P and j not in TRUTH for j in s),nuisance=sum(j>=5*P for j in s),id_mse=np.mean((i-ip)**2),ood_mse=np.mean((t-pr)**2),causal_mse=np.mean((tf-pr)**2),tail_causal_mse=np.mean((tf[tail]-pr[tail])**2),support=','.join(map(str,s)))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--reps',type=int,default=10);ap.add_argument('--n',type=int,default=5000);ap.add_argument('--out',default='results/gated_feature_runs.tsv');a=ap.parse_args();rows=[]
 for sc in ('iid','shifting_proxy','stable_proxy'):
  for seed in range(a.reps):
   rows.extend(trial(20261216+seed,a.n,sc));pd.DataFrame(rows).to_csv(a.out,sep='\t',index=False)
  print(sc,pd.DataFrame(rows).query('scenario==@sc').groupby('method')[['terms','exact','tail_exact','wrong_gate','nuisance','id_mse','ood_mse','causal_mse','tail_causal_mse']].mean().round(3).to_string(),flush=True)
 df=pd.DataFrame(rows);df.groupby(['scenario','method']).mean(numeric_only=True).drop(columns='seed').to_csv(Path(a.out).with_name('gated_feature_summary.tsv'),sep='\t')
if __name__=='__main__':main()
