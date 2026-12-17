import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import numpy as np, torch, json, sys
from scipy import sparse
from sklearn.linear_model import Ridge
from torch.nn import functional as F
from itertools import combinations
from pathlib import Path
torch.set_num_threads(2)
K,L,M=9,80,96; V=4**K; POW=4**np.arange(K-1,-1,-1)
def construct(seed):
 r=np.random.default_rng(seed); motifs=r.integers(0,4,(M,K))
 for i in range(M):
  while any(min(np.sum(motifs[i]!=m),np.sum(motifs[i]!=3-m[::-1]))<3 for m in motifs[:i]):motifs[i]=r.integers(0,4,K)
 pwm=np.full((M,4,K),.02)
 for i in range(M):
  pwm[i,motifs[i],np.arange(K)]=.94
  for j in r.choice(K,2,replace=False):
   other=r.choice(np.flatnonzero(np.arange(4)!=motifs[i,j]));pwm[i,motifs[i,j],j]=.54;pwm[i,other,j]=.42
 p=.5*np.arange(1,M+1)**(-1.35);beta=r.choice([-1.,1.],M)*r.uniform(2,4,M);beta[7::8]=0;gate=r.integers(0,3,M);pairs=np.array([(i,i+30) for i in range(8,24,2)]);gamma=r.choice([-1.,1.],len(pairs))*r.uniform(2,4,len(pairs));gamma[-2:]=0
 return r,pwm,p,beta,gate,pairs,gamma
def sample(r,pwm,i):return np.array([r.choice(4,p=pwm[i,:,j]) for j in range(K)])
def put(x,m,s,r):x[s:s+K]=m if r.random()<.5 else 3-m[::-1]
def gen(r,n,pwm,p,pairs):
 x=r.integers(0,4,(n,L),dtype=np.int16);c=r.integers(0,2,n)
 for i in range(n):
  h=list(np.flatnonzero(r.random(M)<p))
  for j,(a,b) in enumerate(pairs):
   if r.random()<.014/(j+1)**.8:h.extend((a,b))
  h=list(dict.fromkeys(h))
  for j,s in zip(r.permutation(h),r.permutation(8)):put(x[i],sample(r,pwm,j),int(s)*10,r)
 return x,c
def af(x,f):
 x=F.one_hot(torch.from_numpy(x.astype(np.int64)),4).permute(0,2,1).float()
 with torch.no_grad():return torch.sigmoid(3*(torch.cat([torch.maximum(F.conv1d(z,f).amax(-1),F.conv1d(z,f.flip((1,2))).amax(-1)) for z in x.split(256)])+1.5)).numpy()
def truth(a,c,beta,gate,pairs,gamma):return (a*((gate[None,:]==0)|(gate[None,:]==c[:,None]+1)))@beta+(a[:,pairs[:,0]]*a[:,pairs[:,1]]*(c[:,None]==1))@gamma
def pairs_test(r,pwm,p,pairs):
 a,c=gen(r,M*32,pwm,p,pairs);b=a.copy()
 for i in range(len(a)):put(b[i],sample(r,pwm,i//32),int(r.integers(0,L-K+1)),r)
 q,c2=gen(r,len(pairs)*32,pwm,p,pairs);q10=q.copy();q01=q.copy();q11=q.copy()
 for i in range(len(q)):
  j=i//32;u,v=pairs[j];s,t=r.choice(np.arange(8)*10,2,replace=False);w=sample(r,pwm,u);z=sample(r,pwm,v)
  if r.random()<.5:w=3-w[::-1]
  if r.random()<.5:z=3-z[::-1]
  q10[i,s:s+K]=q11[i,s:s+K]=w;q01[i,t:t+K]=q11[i,t:t+K]=z
 return [a,b,q,q10,q01,q11],c,c2
def canon(x):
 z=np.asarray(x).copy();r=np.zeros_like(z)
 for _ in range(K):r=4*r+3-z%4;z=z//4
 return np.minimum(x,r)
def matrix(x):
 a=canon(np.lib.stride_tricks.sliding_window_view(x,K,axis=1)@POW)
 z=sparse.csr_matrix((np.ones(a.size,dtype=np.float32),(np.repeat(np.arange(len(x)),a.shape[1]),a.ravel())),shape=(len(x),V));z.data[:]=1
 return z
def word(k):return ''.join('ACGT'[int(v)] for v in (k//POW)%4)
def neighbors(k):
 digits=(k//POW)%4; ds=[(j,int((b-d)*w)) for j,(d,w) in enumerate(zip(digits,POW)) for b in range(4) if b!=d];ids=canon(k+np.array([d for j,d in ds]));return [(int(a),j,d) for a,(j,d) in zip(ids,ds)]
def feats(X,bank):
 out=np.empty((X.shape[0],len(bank)),np.float32)
 for i,g in enumerate(bank):out[:,i]=np.asarray(X[:,list(g)].sum(1)).ravel()>0
 return out
def design(a,c):return np.column_stack([a*(c[:,None]==0),a*(c[:,None]==1),c]).astype(np.float32)
def score(X,r,c):
 zs=[];cs=[]
 for k in (0,1):
  ix=c==k;Z=X[ix];v=r[ix]-r[ix].mean();cnt=np.asarray(Z.sum(0)).ravel();zs.append(np.asarray(Z.T@v).ravel()/np.sqrt(np.maximum(cnt*(1-cnt/ix.sum()),1)));cs.append(cnt)
 return np.array(zs),np.array(cs)
def candidate_groups(k,z,count,mode):
 ns=neighbors(k)
 if mode=='broad':return [tuple(sorted(set([k]+[a for a,*_ in ns])))]
 v=z[:,k];norm=np.linalg.norm(v);opts=[]
 for a,j,d in ns:
  if count[:,a].sum()<2:continue
  support=float(z[:,a]@v/max(norm,1e-8))
  if support>.75:opts.append((support,a,j,d))
 opts=sorted(opts,reverse=True)[:4];out=[(k,)];out.extend(tuple(sorted({k,a})) for _,a,j,d in opts)
 for (_,a,j,d),(_,b,h,e) in combinations(opts,2):
  if j!=h:out.append(tuple(sorted({k,a,b,int(canon(k+d+e))})))
  else:out.append(tuple(sorted({k,a,b})))
 return list(dict.fromkeys(out))
def group_score(X,gs,r,c):
 a=feats(X,gs);v=0
 for j in (0,1):
  ix=c==j;b=a[ix];cnt=b.sum(0);v=v+(b.T@(r[ix]-r[ix].mean()))**2/np.maximum(cnt*(1-cnt/ix.sum()),1)
 return np.sqrt(v)
def grow(X,y,c,mode,budget=96):
 residual=y.copy();bank=[];covered=set()
 for _ in range(budget//12):
  z,count=score(X,residual,c);rank=np.sqrt((z*z).sum(0));rank[count.sum(0)<3]=-1
  if covered:rank[list(covered)]=-1
  top=np.argpartition(rank,-160)[-160:];top=top[np.argsort(-rank[top])]
  if mode=='exact':new=[(int(k),) for k in top[:12]]
  else:
   candidates=list(dict.fromkeys(g for k in top[:64] for g in candidate_groups(int(k),z,count,mode)));candidates=[g for g in candidates if not set(g).issubset(covered)];scores=group_score(X,candidates,residual,c)
   if mode=='supported':scores-=.3*np.sqrt(np.array([len(g)-1 for g in candidates]))
   new=[];local=set()
   for idx in np.argsort(-scores):
    g=candidates[idx]
    if set(g)&local:continue
    new.append(g);local.update(g)
    if len(new)==12:break
  bank+=new;covered.update(k for g in new for k in g);a=design(feats(X,bank),c);m=Ridge(alpha=5).fit(a,y);residual=y-m.predict(a)
 return bank
def run(seed):
 r,pwm,p,beta,gate,pairs,gamma=construct(seed);lo=np.log2(np.maximum(pwm,1e-5)/.25);f=torch.tensor(lo-lo.max(1,keepdims=True),dtype=torch.float32)
 x,c=gen(r,9500,pwm,p,pairs);oracle=af(x,f);t=truth(oracle,c,beta,gate,pairs,gamma);y=t+r.normal(0,2,len(x));ab,c1,c2=pairs_test(r,pwm,p,pairs)
 afs=[af(a,f) for a in ab];tt=[truth(a,cc,beta,gate,pairs,gamma) for a,cc in zip(afs,[c1,c1,c2,c2,c2,c2])];td=tt[1]-tt[0];ti=tt[5]-tt[3]-tt[4]+tt[2];support=(oracle[:6000]>.5).sum(0)
 X=matrix(x).tocsc();XX=[matrix(a).tocsc() for a in ab];D=X[:4500].tocsc();out=[]
 def record(name,A,AA,bank=None,extra_penalty=None):
  scale=np.ones(A.shape[1],np.float32) if extra_penalty is None else extra_penalty;ds=design(A*scale,c);models=[Ridge(alpha=l).fit(ds[:6000],y[:6000]) for l in (1,5,20,80)];m=min(models,key=lambda m:np.mean((m.predict(ds[6000:7500])-y[6000:7500])**2));pp=[m.predict(design(a*scale,cc)) for a,cc in zip(AA,[c1,c1,c2,c2,c2,c2])];d=pp[1]-pp[0];di=pp[5]-pp[3]-pp[4]+pp[2];rows=[];inter=[]
  for j in range(M):
   for context in (0,1):
    ix=(np.arange(M*32)//32==j)&(c1==context);a,b=td[ix],d[ix];rows.append(dict(rank=j+1,context=context,beta=float(beta[j]),gate=int(gate[j]),support=int(support[j]),n=int(ix.sum()),true=float(a.mean()),pred=float(b.mean()),mse=float(np.mean((a-b)**2)),energy=float(np.mean(a*a))))
  for j in range(len(pairs)):
   for context in (0,1):
    ix=(np.arange(len(pairs)*32)//32==j)&(c2==context);a,b=ti[ix],di[ix];inter.append(dict(pair=pairs[j].tolist(),gamma=float(gamma[j]),context=context,n=int(ix.sum()),true=float(a.mean()),pred=float(b.mean()),mse=float(np.mean((a-b)**2)),energy=float(np.mean(a*a))))
  good=[v for v in rows if v['beta'] and (v['gate']==0 or v['gate']==v['context']+1)];bins=[float(np.mean([1-v['mse']/max(v['energy'],1e-6) for v in good if i<v['rank']<=i+24])) for i in range(0,M,24)]
  res=dict(method=name,seed=seed,iid=float(np.mean((m.predict(ds[7500:])-t[7500:])**2)),skill_bins=bins,pair_skill=float(np.mean([1-v['mse']/max(v['energy'],1e-6) for v in inter if v['gamma'] and v['context']==1])),null_mse=float(np.mean([v['mse'] for v in rows if not v['beta']])),columns=A.shape[1],alpha=m.alpha,rows=rows,interactions=inter,bank=[[word(k) for k in g] for g in bank] if bank is not None else None);out.append(res);print(seed,name,{k:res[k] for k in ('iid','skill_bins','pair_skill','null_mse','columns')},flush=True);Path(f"{'extension' if os.getenv('EXT_ONLY') else 'results'}_{seed}.json").write_text(json.dumps(out,indent=2))
 modes=('exact','broad','supported') if not os.getenv('EXT_ONLY') else ('supported',)
 for mode in modes:
  bank=grow(D,y[:4500],c[:4500],mode);A=feats(X,bank);AA=[feats(a,bank) for a in XX];record(mode,A,AA,bank)
  if mode=='supported':
   # Exact-word correction channels for multi-word abstractions; retain pooled parent.
   private=sorted({k for g in bank if len(g)>1 for k in g if D[:,k].nnz>=3})
   P=feats(X,[(k,) for k in private]);PP=[feats(a,[(k,) for k in private]) for a in XX]
   AC=np.column_stack([A,P]);AAC=[np.column_stack([a,b]) for a,b in zip(AA,PP)]
   # Select relative shrinkage on the original validation split only.
   best=None
   for v in (.15,.35,.7,1.):
    scale=np.r_[np.ones(A.shape[1]),np.full(P.shape[1],v)]
    z=design(AC*scale,c)
    for l in (1,5,20,80):
     mod=Ridge(alpha=l).fit(z[:6000],y[:6000]);err=np.mean((mod.predict(z[6000:7500])-y[6000:7500])**2)
     if best is None or err<best[0]:best=(err,scale)
   record('supported_private',AC,AAC,bank,best[1])
   # Rank pair products by residual score after joint fitting of the main bank.
   u,v=np.triu_indices(A.shape[1],1);Z=A[:4500,u]*A[:4500,v];zz=design(A[:4500],c[:4500]);res=y[:4500]-Ridge(alpha=5).fit(zz,y[:4500]).predict(zz);zscore=0
   for g in (0,1):
    ix=c[:4500]==g;d=Z[ix];cnt=d.sum(0);zscore=zscore+(d.T@(res[ix]-res[ix].mean()))**2/np.maximum(cnt*(1-cnt/ix.sum()),1)
   zscore[Z.sum(0)<3]=-1;order=np.argsort(-zscore);order=order[zscore[order]>=0][:64];best=None
   for size in (16,32,64):
    ids=order[:size];E=A[:,u[ids]]*A[:,v[ids]];z=np.column_stack([A,E]);
    for vscale in (.35,.7,1.):
     scale=np.r_[np.ones(A.shape[1]),np.full(E.shape[1],vscale)];q=design(z*scale,c)
     for l in (1,5,20,80):
      mod=Ridge(alpha=l).fit(q[:6000],y[:6000]);err=np.mean((mod.predict(q[6000:7500])-y[6000:7500])**2)
      if best is None or err<best[0]:best=(err,ids,scale)
   _,ids,scale=best;record('supported_pairs',np.column_stack([A,A[:,u[ids]]*A[:,v[ids]]]),[np.column_stack([a,a[:,u[ids]]*a[:,v[ids]]]) for a in AA],bank,scale)
 record('oracle_pwm',oracle,afs);return out
if __name__=='__main__':
 for s in map(int,sys.argv[1:]):run(s)
