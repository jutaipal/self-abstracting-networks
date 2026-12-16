"""Unknown pair gates. Compare feature-centred and global search on identical candidates."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd,itertools,argparse
from scipy.stats import norm,chi2
from sklearn.linear_model import lasso_path
from pathlib import Path
import torch
from torch import nn
P=24; Q=24; pairs=list(itertools.combinations(range(P),2)); I,J=np.array(pairs).T; F=P+2*len(pairs)+Q
truth=np.r_[np.arange(4),P+2*np.array([pairs.index((j,j+4)) for j in range(20)])+np.arange(20)%2]; beta=1.5/(1+np.arange(24))**.12

def gen(seed,n,envs,case,test=False):
 rng=np.random.default_rng(seed);rows=[]
 for e in envs:
  p=.75/(1+np.arange(P))**.65;p[4:]*=np.where((np.arange(4,P)+e)%5==0,0,1.25)
  a=rng.random((n,P))<p;x=rng.normal(size=(n,P));d=x[:,I]*x[:,J];z=rng.normal(size=(n,Q));sg=np.ones(Q) if case=='stable' else np.where((np.arange(Q)+e)%4==0,-1,1)
  if test:sg=-sg
  proxy=z*sg+.5*rng.normal(size=z.shape);X=np.column_stack([a*x,np.stack([d*(a[:,I]|a[:,J]),d*(a[:,I]&a[:,J])],axis=2).reshape(n,-1),proxy]).astype('float32');f=X[:,truth]@beta;y=f+.8*rng.normal(size=n)+(0 if case=='clean' else .48*z.sum(1));rows.append((X,y,f,np.column_stack([x,a,proxy]).astype('float32'),np.full(n,e)))
 return tuple(np.concatenate(v) for v in zip(*rows))
def stats(X,y):
 x=X.astype(float);m=x.mean(0);ym=y.mean();x-=m;return x.T@x,x.T@(y-ym),m,ym
def fit(st,s):
 g,h,*_=st;return np.linalg.lstsq(g[np.ix_(s,s)],h[s],rcond=1e-9)[0] if len(s) else np.empty(0)
def pred(st,s,X):return st[3]+(X[:,s]-st[2][s])@fit(st,s)
def meta(b,v):
 w=1/v;t=w.sum(0);m=np.divide((b*w).sum(0),t,out=np.zeros_like(t),where=t>0);df=(w>0).sum(0)-1;return m,m*np.sqrt(t),chi2.sf(((b-m)**2*w).sum(0),np.maximum(df,1)),df
def slopes(X,y,env,sel=None):
 bs=[];vs=[]
 for e in np.unique(env):
  a=X[env==e].astype(float);a-=a.mean(0);z=y[env==e];z=z-z.mean()
  if sel is None:
   g=(a*a).sum(0);h=a.T@z;b=np.divide(h,g,out=np.zeros(F),where=g>1e-8);v=np.divide((a*a*(z[:,None]-a*b)**2).sum(0),g*g,out=np.full(F,np.inf),where=g>1e-8)
   for i in range(P,P+2*len(pairs),2):
    A=a[:,i:i+2];G=A.T@A
    if np.linalg.det(G)>1e-7:
     inv=np.linalg.inv(G);w=inv@h[i:i+2];r=z-A@w;b[i:i+2]=w;v[i:i+2]=np.diag(inv@(A.T@(A*r[:,None]**2))@inv)
  else:
   a=a[:,sel];ok=(a*a).sum(0)>1e-8;A=a[:,ok];inv=np.linalg.pinv(A.T@A,rcond=1e-9);w=inv@A.T@z;r=z-A@w;b=np.zeros(len(sel));v=np.full(len(sel),np.inf);b[ok]=w;v[ok]=np.diag(inv@(A.T@(A*r[:,None]**2))@inv)
  bs.append(b);vs.append(np.maximum(v,1e-15))
 return np.array(bs),np.array(vs)
def discover(X,y,e,V,z,ve,stable):
 m,t,h,df=meta(*slopes(X,y,e));rank=abs(t)
 if stable:rank[(h<.005)|(df<1)]=-np.inf
 for i in range(P,P+2*len(pairs),2):rank[i+int(rank[i]>=rank[i+1])]=-np.inf
 s=np.flatnonzero(rank>2.5)
 if not len(s):return s
 mc,tc,hc,dfc=meta(*slopes(V,z,ve,s));p=norm.sf(np.sign(m[s])*tc)
 if stable:p[(hc<.005)|(dfc<1)]=1
 keep=[]
 for i,j in enumerate(np.argsort(p)):
  if p[j]>.05/(len(s)-i):break
  keep.append(s[j])
 return np.array(keep,int)
def path(st):
 g,h,*_=st;dg=np.diag(g);s=[];out=[np.array([],int)]
 for _ in range(60):
  if s:
   c=g[:,s];iv=np.linalg.pinv(g[np.ix_(s,s)],rcond=1e-9);r=h-c@(iv@h[s]);den=dg-(c@iv*c).sum(1)
  else:r=h;den=dg
  gain=np.divide(r*r,den,out=np.full(F,-np.inf),where=den>1e-7);gain[s]=-np.inf;s.append(int(np.argmax(gain)));out.append(np.array(s))
 return out
def mlp(X,y,V,z,T,seed):
 torch.manual_seed(seed);torch.set_num_threads(1);m=X.mean(0);sd=X.std(0);sd[sd<1e-6]=1;X,V,T=[torch.from_numpy((a-m)/sd) for a in (X,V,T)];y=torch.tensor(y,dtype=torch.float32);z=torch.tensor(z,dtype=torch.float32)
 net=nn.Sequential(nn.Linear(X.shape[1],96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,1));opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001);best=None
 for ep in range(30):
  for ix in torch.randperm(len(y)).split(256):
   opt.zero_grad();loss=(net(X[ix]).flatten()-y[ix]).square().mean();loss.backward();opt.step()
  with torch.no_grad():
   v=(net(V).flatten()-z).square().mean().item()
   if best is None or v<best[0]:best=(v,net(T).flatten().numpy().copy())
 return best[1]
def trial(seed,n,case):
 X,y,_,rx,e=gen(seed*11+1,n,range(4),case);V,z,_,rv,ve=gen(seed*11+2,n,range(4),case);T,t,f,rt,te=gen(seed*11+3,2*n,range(4,6),case,True);st=stats(X,y);full=stats(np.vstack([X,V]),np.r_[y,z]);s=discover(X,y,e,V,z,ve,True);p=discover(X,y,e,V,z,ve,False);ps=path(st)
 def val(s,worst=False):
  er=(z-pred(st,s,V))**2;return max(er[ve==i].mean() for i in np.unique(ve)) if worst else er.mean()
 sd=np.sqrt(np.diag(st[0])/len(y));sd[sd<1e-8]=1;al,co,_=lasso_path((X-st[2])/sd,y-st[3],alphas=np.geomspace(.25,.002,25),max_iter=2000);k=np.argmin(((V-st[2])@(co/sd[:,None])+st[3]-z[:,None]).__pow__(2).mean(0));ls=np.flatnonzero(abs(co[:,k])>1e-7)
 methods={'feature':s,'pooled':p,'global_size':ps[min(len(s),60)],'global_val':min(ps,key=val),'global_worst':min(ps,key=lambda s:val(s,True)),'lasso_refit':ls,'oracle':truth,'MLP_raw':None,'MLP_dictionary':None};base=np.column_stack([np.ones(len(T)),T[:,truth]]);tail=truth[12:];active=np.any(T[:,tail]!=0,axis=1)
 for name,s in methods.items():
  if s is None:pr=mlp(rx if name=='MLP_raw' else X,y,rv if name=='MLP_raw' else V,z,rt if name=='MLP_raw' else T,seed)
  else:pr=pred(full,s,T)
  est=np.linalg.lstsq(base,pr,rcond=1e-8)[0][1:];yield dict(seed=seed,case=case,method=name,terms=len(s) if s is not None else np.nan,exact=len(set(s)&set(truth)) if s is not None else np.nan,tail_exact=len(set(s)&set(tail)) if s is not None else np.nan,tail_effect=np.mean(abs(est[12:]-beta[12:])<=.25*beta[12:]),ood_mse=np.mean((t-pr)**2),causal_mse=np.mean((f-pr)**2),tail_mse=np.mean((f[active]-pr[active])**2))
def main():
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=4);p.add_argument('--n',type=int,default=2000);p.add_argument('--out',default='gated_pair_runs.tsv');a=p.parse_args();rows=[]
 for case in ('clean','shift','stable'):
  for i in range(a.reps):
   rows.extend(trial(20261216+i,a.n,case));df=pd.DataFrame(rows);df.to_csv(a.out,sep='\t',index=False);print(case,i,flush=True)
 df=pd.DataFrame(rows);s=df.groupby(['case','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(Path(a.out).with_name('gated_pair_summary.tsv'),sep='\t');print(s.round(3).to_string())
if __name__=='__main__':main()
