"""IID supplied-gate benchmark: identical dictionary, different search criteria."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
from sklearn.linear_model import lasso_path
D=24; J=13
I,K=np.array(list(itertools.combinations(range(D),2))).T
M=D+len(I)
P=np.r_[.65,.35*np.arange(1,J,dtype=float)**(-.8)/np.sum(np.arange(1,J,dtype=float)**(-.8))]
SIG=np.r_[6.,np.full(J-1,.5)]
def sample(r,n,b,sig):
 g=r.choice(J,n,p=P);out=[]
 for j in range(J):
  x=r.choice([-1.,1.],size=(sum(g==j),D));x=np.column_stack([x,x[:,I]*x[:,K]]);y=x@b[j]+r.normal(0,sig[j],len(x));out.append((x,y))
 return out
def sufficient(data):return [(x.T@x,x.T@y,y@y,len(y)) for x,y in data]
def fit(g,h,s):return np.linalg.lstsq(g[np.ix_(s,s)],h[s],rcond=1e-9)[0] if len(s) else np.empty(0)
def coefficients(st,ss):
 w=np.zeros((J,M))
 for j,(g,h,_,_) in enumerate(st):w[j,ss[j]]=fit(g,h,ss[j])
 return w
def score(st,s,kind):
 g,h,yy,n=st;w=fit(g,h,s);rss=yy-h[s]@w;den=np.diag(g).copy();r=h.copy()
 if s:
  c=g[:,s];inv=np.linalg.pinv(g[np.ix_(s,s)],rcond=1e-9);r-=c@w;den-=np.sum((c@inv)*c,axis=1)
 gain=np.divide(r*r,den,out=np.zeros(M),where=den>1e-7);gain[s]=0;df=n-len(s)-1
 if df<5:return np.full(M,-np.inf)
 v=gain if kind=='loss' else -np.log(np.maximum(t.sf(np.sqrt(gain/np.maximum((rss-gain)/df,1e-12)),df),1e-300))
 v[s]=-np.inf;v[den<=1e-7]=-np.inf;return v
def path(st,kind,steps):
 ss=[[] for _ in range(J)];states=[[s.copy() for s in ss]];scores=[score(st[j],ss[j],kind) for j in range(J)];evidence=[]
 for _ in range(steps):
  j,k=np.unravel_index(np.argmax(scores),(J,M));v=scores[j][k]
  if not np.isfinite(v):break
  evidence.append(v);ss[j].append(k);states.append([s.copy() for s in ss]);scores[j]=score(st[j],ss[j],kind)
 return states,np.array(evidence)
def mse(st,w):return sum(yy-2*h@a+a@g@a for (g,h,yy,n),a in zip(st,w))/sum(q[3] for q in st)
def confirm(st,ss,discovery):
 cand=[]
 for j,(g,h,yy,n) in enumerate(st):
  s=ss[j];w=fit(g,h,s);df=n-len(s)
  if not len(s) or df<5:continue
  var=np.maximum((yy-h[s]@w)/df,1e-12)*np.diag(np.linalg.pinv(g[np.ix_(s,s)],rcond=1e-9));d=fit(discovery[j][0],discovery[j][1],s)
  for k,p in zip(s,t.sf(np.sign(d)*w/np.sqrt(np.maximum(var,1e-12)),df)):cand.append((float(p),j,k))
 out=[[] for _ in range(J)]
 for i,(p,j,k) in enumerate(sorted(cand)):
  if p>.05/(len(cand)-i):break
  out[j].append(k)
 return out
def lasso(tr,va,full,weighted=False,adaptive=False):
 st=sufficient(tr);sc=np.sqrt(np.array([q[3] for q in st])/sum(q[3] for q in st));scale=np.ones(J)
 if weighted or adaptive:
  for j,(g,h,yy,n) in enumerate(st):
   s=[]
   for _ in range(3):s.append(int(np.argmax(score(st[j],s,'loss'))))
   scale[j]=1/np.sqrt(max((yy-h[s]@fit(g,h,s))/(n-len(s)),.01))
 alphas=np.geomspace(3.,.002,45) if adaptive else np.geomspace(.5,.001,35);curves=[]
 penalty=(np.array([1/scale[j]/np.sqrt(q[3]) for j,q in enumerate(st)]) if adaptive else 1/(sc*scale**2))
 for j,(x,y) in enumerate(tr):
  _,co,_=lasso_path(x,y,alphas=alphas*penalty[j],max_iter=1500,tol=1e-4);curves.append(co)
 errs=np.zeros(len(alphas));nv=sum(len(y) for x,y in va)
 for j,(x,y) in enumerate(va):errs+=np.sum((y[:,None]-x@curves[j])**2,axis=0)/nv
 k=int(np.argmin(errs));out=[]
 for j,(x,y) in enumerate(full):
  _,co,_=lasso_path(x,y,alphas=[alphas[k]*penalty[j]],max_iter=1500,tol=1e-4);out.append(co[:,0])
 return np.array(out)
def trial(seed,n,nt,case,regularized=True):
 r=np.random.default_rng(seed);b=np.zeros((J,M));b[0,:2]=[2.5,1.5]
 for j in range(1,J):b[j,D+r.integers(len(I))]=r.choice([-1,1])*1.3
 sig=SIG if case=='heterogeneous' else np.full(J,1.)
 tr=sample(r,n,b,sig);va=sample(r,n,b,sig);te=sample(r,nt,b,sig);full=[(np.vstack([x,z]),np.r_[y,v]) for (x,y),(z,v) in zip(tr,va)]
 st,sv,sf,tt=map(sufficient,(tr,va,full,te));gs,ge=path(st,'loss',90);fs,fe=path(st,'evidence',90)
 cutoff=-np.log(.05/(2*J*M*90));k=next((i for i,e in enumerate(fe) if e<cutoff),len(fe));sel=confirm(sv,fs[k],st);size=sum(map(len,sel))
 def best(states):return min(states,key=lambda s:mse(sv,coefficients(st,s)))
 models={'global_matched':coefficients(sf,gs[min(size,len(gs)-1)]),'global_validation':coefficients(sf,best(gs)), 'evidence_validation':coefficients(sf,best(fs)), 'feature_confirm':coefficients(sf,sel),'oracle':coefficients(sf,[np.flatnonzero(q).tolist() for q in b])}
 if regularized:models.update(lasso=lasso(tr,va,full),weighted_lasso=lasso(tr,va,full,True),adaptive_lasso=lasso(tr,va,full,adaptive=True))
 rows=[]
 if seed==45100 and case=='heterogeneous':
  trace=[]
  for label,states in [('global',gs),('evidence',fs)]:
   for k,ss in enumerate(states):
    w=coefficients(st,ss);support=abs(w)>1e-7;trace.append(dict(method=label,step=k,train_mse=mse(st,w),validation_mse=mse(sv,w),population_excess=np.sum(P[:,None]*(w-b)**2),true=(support&(b!=0)).sum(),false=(support&(b==0)).sum()))
  pd.DataFrame(trace).to_csv(Path(__file__).with_name('path_example.tsv'),sep='\t',index=False)
 for name,w in models.items():
  support=abs(w)>1e-7;truth=b!=0;excess=np.sum(P[:,None]*(w-b)**2);rows.append(dict(seed=seed,case=case,method=name,terms=support.sum(),true=(support&truth).sum(),rare=(support[1:]&truth[1:]).sum(),false=(support&~truth).sum(),test_mse=mse(tt,w),population_mse=excess+P@sig**2,excess_mse=excess))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=20);p.add_argument('--n',type=int,default=3000);p.add_argument('--test',type=int,default=20000);p.add_argument('--seed',type=int,default=45100);p.add_argument('--out',default='fog_runs.tsv');p.add_argument('--cases',nargs='+',default=['heterogeneous','homogeneous']);p.add_argument('--no-lasso',action='store_true');a=p.parse_args();rows=[]
 for case in a.cases:
  for i in range(a.reps):
   rows.extend(trial(a.seed+i,a.n,a.test,case,not a.no_lasso));pd.DataFrame(rows).to_csv(a.out,sep='\t',index=False);print(case,i,flush=True)
 df=pd.DataFrame(rows);summary=df.groupby(['case','method']).mean(numeric_only=True).drop(columns='seed');summary.to_csv(Path(a.out).with_name('fog_summary.tsv'),sep='\t');print(summary.round(4).to_string())
