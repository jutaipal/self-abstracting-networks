"""Conditional boundary revisions on unchanged MR004. Run beside retest.py."""
import retest as m
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from sklearn.linear_model import Ridge
from itertools import combinations
from pathlib import Path
import json,sys,torch

def run(seed):
 r,pwm,p,beta,gate,pairs,gamma=m.construct(seed)
 lo=np.log2(np.maximum(pwm,1e-5)/.25);f=torch.tensor(lo-lo.max(1,keepdims=True),dtype=torch.float32)
 x,c=m.gen(r,9500,pwm,p,pairs);oracle=m.af(x,f);t=m.truth(oracle,c,beta,gate,pairs,gamma);y=t+r.normal(0,2,len(x))
 ab,c1,c2=m.pairs_test(r,pwm,p,pairs);contexts=[c1,c1,c2,c2,c2,c2]
 afs=[m.af(a,f) for a in ab];tt=[m.truth(a,cc,beta,gate,pairs,gamma) for a,cc in zip(afs,contexts)]
 td=tt[1]-tt[0];ti=tt[5]-tt[3]-tt[4]+tt[2]
 X=m.matrix(x).tocsc();XX=[m.matrix(a).tocsc() for a in ab];D=X[:4500].tocsc()
 bank=m.grow(D,y[:4500],c[:4500],'supported')
 candidates=set()
 counts=np.asarray(D.sum(0)).ravel()
 for g in bank:
  for k in range(1,len(g)):
   candidates.update(tuple(v) for v in combinations(g,k))
  for a in g:
   candidates.update((b,) for b,*_ in m.neighbors(a) if b not in g and counts[b]>=3)
 candidates=sorted(candidates-set(bank))
 P=m.feats(X,candidates)
 keep=np.flatnonzero(P[:4500].sum(0)>=3)
 # Deduplicate binary discovery columns, preserving first deterministic candidate.
 seen=set();ids=[]
 for i in keep:
  key=np.packbits(P[:4500,i].astype(bool)).tobytes()
  if key not in seen:seen.add(key);ids.append(i)
 candidates=[candidates[i] for i in ids];P=P[:,ids]
 A=m.feats(X,bank);AA=[m.feats(a,bank) for a in XX];PP=[m.feats(a,candidates) for a in XX]
 base=m.design(A,c).astype(float)
 # Each candidate has two independent context coefficients.
 Z=m.design(P,c)[:,:-1].astype(float);n=len(candidates)
 yd=y[:4500];yc=y[4500:6000];zd=Z[:4500];zc=Z[4500:6000]
 out=[]
 def record(name,selected,trace):
  a=np.column_stack([A,P[:,selected]]);aa=[np.column_stack([v,w[:,selected]]) for v,w in zip(AA,PP)]
  design=m.design(a,c);mods=[Ridge(alpha=l).fit(design[:6000],y[:6000]) for l in (1,5,20,80)]
  model=min(mods,key=lambda z:np.mean((z.predict(design[6000:7500])-y[6000:7500])**2))
  pred=[model.predict(m.design(v,cc)) for v,cc in zip(aa,contexts)]
  delta=pred[1]-pred[0];inter=pred[5]-pred[3]-pred[4]+pred[2]
  bins=[]
  for start in range(0,m.M,24):
   skill=[]
   for j in range(start,start+24):
    for k in (0,1):
     if beta[j]==0 or gate[j] not in (0,k+1):continue
     ix=(np.arange(len(td))//32==j)&(c1==k)
     skill.append(1-np.mean((delta[ix]-td[ix])**2)/max(np.mean(td[ix]**2),1e-6))
   bins.append(float(np.mean(skill)))
  pair_skill=float(np.mean([1-np.mean((inter[ix]-ti[ix])**2)/max(np.mean(ti[ix]**2),1e-6) for j in range(len(pairs)) if gamma[j] for ix in [(np.arange(len(ti))//32==j)&(c2==1)]]))
  null_mse=float(np.mean([np.mean((delta[ix]-td[ix])**2) for j in range(m.M) if not beta[j] for k in (0,1) for ix in [(np.arange(len(td))//32==j)&(c1==k)]]))
  q=dict(method=name,iid=float(np.mean((model.predict(design[7500:])-t[7500:])**2)),skill_bins=bins,pair_skill=pair_skill,null_mse=null_mse,channels=a.shape[1],alpha=model.alpha,validation=float(np.mean((model.predict(design[6000:7500])-y[6000:7500])**2)),selected=[list(map(m.word,candidates[i])) for i in selected],trace=trace)
  out.append(q);print(seed,name,{k:q[k] for k in ('iid','skill_bins','channels','validation')},flush=True)
  Path(f'conditional_{seed}.json').write_text(json.dumps(dict(seed=seed,candidates=n,bank=[list(map(m.word,g)) for g in bank],results=out),indent=2))
 def select(mode):
  sel=[];trace=[]
  for step in range(12):
   # Unpenalized intercept handled by discovery centering.
   B=np.column_stack([base,Z[:,sel],Z[:,np.array(sel,dtype=int)+n]])
   mu=B[:4500].mean(0);b=B[:4500]-mu;bc=B[4500:6000]-mu
   zmu=zd.mean(0);z=zd-zmu;zv=zc-zmu
   G=b.T@b+5*np.eye(b.shape[1]);L=cho_factor(G)
   w=cho_solve(L,b.T@(yd-yd.mean()));res=yd-yd.mean()-b@w;rc=yc-yd.mean()-bc@w
   cross=b.T@z;Q=cho_solve(L,cross)
   S=(z*z).sum(0)+5-(cross*Q).sum(0);S=np.maximum(S,1e-8)
   off=(z[:,:n]*z[:,n:]).sum(0)-(cross[:,:n]*Q[:,n:]).sum(0)
   v=z.T@res;det=np.maximum(S[:n]*S[n:]-off**2,1e-8)
   a=(S[n:]*v[:n]-off*v[n:])/det;b2=(S[:n]*v[n:]-off*v[:n])/det
   conditional=v[:n]*a+v[n:]*b2
   marginal=(v*v/np.maximum((z*z).sum(0),1)).reshape(2,n).sum(0)
   scores=conditional if mode=='conditional' else marginal
   scores[sel]=-np.inf
   top=np.argsort(-scores)[:16];top=top[np.isfinite(scores[top])]
   if not len(top):break
   change=(zv[:,top]-bc@Q[:,top])*a[top]+(zv[:,top+n]-bc@Q[:,top+n])*b2[top]
   gain=np.mean(rc**2)-np.mean((rc[:,None]-change)**2,axis=0);j=int(np.argmax(gain))
   if gain[j]<=.001:break
   sel.append(int(top[j]));trace.append(dict(step=step+1,gain=float(gain[j]),score=float(scores[top[j]]),group=list(map(m.word,candidates[top[j]]))))
  return sel,trace
 record('frozen',[],[])
 for mode in ('marginal','conditional'):
  sel,trace=select(mode);record(mode,sel,trace)
 record('all_corrections',list(range(n)),[])
 return out
if __name__=='__main__':
 for seed in map(int,sys.argv[1:]):run(seed)
