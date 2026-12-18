"""NumPy subset of ../revisable_pooling/retest.py at 38137e50. Generator and baseline logic unchanged."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
from itertools import combinations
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
