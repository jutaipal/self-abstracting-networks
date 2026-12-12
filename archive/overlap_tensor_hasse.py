import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np, itertools as it, math, csv, sys
from scipy.linalg import solve
from functools import lru_cache
D=6; T=5; DEGS=(3,4); N=420; NV=400; NT=4000
@lru_cache(None)
def alphas(d,k):
 return np.array([a for a in it.product(range(k+1),repeat=d) if sum(a)==k],dtype=int)
def herm(x):
 return np.stack([np.ones_like(x),x,(x*x-1)/np.sqrt(2),(x**3-3*x)/np.sqrt(6),(x**4-6*x*x+3)/np.sqrt(24)],axis=-1)
def basis(x):
 h=herm(x); d=x.shape[1]; out=[]
 for k in DEGS:
  a=alphas(d,k); out.append(np.prod(h[:,np.arange(d)[None,:],a],axis=-1))
 return np.concatenate(out,axis=1)
def base(x): return np.column_stack([np.ones(len(x)),x])
def ridge(Z,y,pen=1e-5): return solve(Z.T@Z+pen*len(y)*np.eye(Z.shape[1]),Z.T@y,assume_a='pos')
# Convert normalized Hermite coefficients into symmetric tensor matricizations.
@lru_cache(None)
def tensor_map(d,k):
 a=alphas(d,k); lookup={tuple(v):i for i,v in enumerate(a)}
 mult=np.array([math.factorial(k)/math.prod(math.factorial(int(j)) for j in v) for v in a]); ids=[]
 for ind in it.product(range(d),repeat=k): ids.append(lookup[tuple(np.bincount(ind,minlength=d))])
 return np.array(ids),mult

def cov_from_coef(b):
 off=0; C=np.zeros((D,D))
 for k in DEGS:
  ids,mult=tensor_map(D,k); n=len(mult); A=(b[off:off+n]/np.sqrt(mult))[ids].reshape(D,-1); C+=A@A.T; off+=n
 return C

def eig(C): return np.linalg.eigh(C)[1][:,::-1]
def groups(): return [tuple(i for i in range(T) if m>>i&1) for m in range(1,1<<T)]
GROUPS=groups(); FULL=(1<<T)-1
PEN=np.array([.0008,.002,.005,.012,.03,.075])

def make(seed,kind,noise):
 rng=np.random.default_rng(seed); V=np.linalg.qr(rng.normal(size=(D,D)))[0]
 memberships={'shared':[(0,1,2,3,4),(0,1,2,3,4)],'overlap':[(0,1,2),(2,3,4),(1,)],'disjoint':[(0,1),(2,3,4),(1,)],'different':[(0,),(1,),(2,),(3,),(4,)]}[kind]
 A=np.zeros((T,len(memberships),2));
 for j,g in enumerate(memberships):
  for i in g: A[i,j]=rng.choice([-1,1],2)*rng.uniform(.55,1.15,2)*(0.65 if kind in ('overlap','disjoint') and j==2 else 1.)
 lin=rng.normal(size=(T,D))*.17
 sets=[]
 for n in (N,NV,NT):
  X=rng.normal(size=(T,n,D)); Y=np.array([X[i]@lin[i]+np.sum(herm(X[i]@V[:,:len(memberships)])[:,:,3:5]*A[i],axis=(1,2)) for i in range(T)])
  sets.append((X,Y+(rng.normal(size=Y.shape)*noise if n!=NT else 0),Y))
 return sets,memberships,V,A

def fit_one(X,y,U):
 Z=np.column_stack([base(X),basis(X@U)]); w=ridge(Z,y); return w,float(np.sum((Z@w-y)**2))
def pred(X,U,w): return np.column_stack([base(X),basis(X@U)])@w

def fit_partition(X,y,C,Ps):
 # Exact partition search over proposed subspaces, including rank 0..3.
 options={}
 for m,g in enumerate(GROUPS,1):
  Us=[eig(sum(C[i] for i in g)),eig(sum(Ps[i] for i in g))]
  opt=[]
  for r in range(4):
   for U0 in Us[:1 if r==0 or len(g)==1 else 2]:
    U=U0[:,:r]; ws=[]; rss=0
    for i in g:
     w,s=fit_one(X[i],y[i],U); ws.append(w); rss+=s
    p=r*(D-r)+len(g)*sum(math.comb(r+k-1,k) if r else 0 for k in DEGS)
    opt.append((rss/(T*N),p,U,ws))
  options[m]=opt
 return options

def partition_models(options,lam,mode):
 best={m:min(opts,key=lambda z:z[0]+lam*z[1]) for m,opts in options.items()}
 if mode=='independent': return [(1<<i,best[1<<i]) for i in range(T)]
 if mode=='forced': return [(FULL,best[FULL])]
 @lru_cache(None)
 def dp(m):
  if not m:return 0,[]
  b=m&-m; s=m; ans=(np.inf,[])
  while s:
   if s&b:
    val,path=dp(m^s); z=best[s]; val+=z[0]+lam*z[1]
    if val<ans[0]:ans=val,path+[(s,z)]
   s=(s-1)&m
  return ans
 return dp(FULL)[1]

def partition_eval(model,X):
 out=np.empty(X.shape[:2]); p=T*(D+1)
 for m,z in model:
  _,cost,U,ws=z;p+=cost
  for i,w in zip(GROUPS[m-1],ws):out[i]=pred(X[i],U,w)
 return out,p

def candidates(C,Ps):
 vs=[]
 for g in GROUPS:
  for U in (eig(sum(C[i] for i in g)),eig(sum(Ps[i] for i in g))):
   for v in U[:,:min(3,len(g)+1)].T:
    if not vs or max(abs(np.array(vs)@v))<.998:vs.append(v)
 return np.array(vs).T

def features(X,V):
 h=herm(X@V)[:,:,3:5]; return h.reshape(len(X),-1)
def overlap_path(X,y,V,lam):
 # Profile out continuous weights; score a simultaneous group recruitment.
 Fs=[features(x,V) for x in X]; Bs=[base(x) for x in X]; M=V.shape[1]
 active=[set() for _ in range(T)]; group={}
 def fit(i):
  cols=[2*j+k for j in sorted(active[i]) for k in range(2)]; Z=np.column_stack([Bs[i],Fs[i][:,cols]])
  Q=np.linalg.qr(Z,mode='reduced')[0]; res=y[i]-Q@(Q.T@y[i]); return Q,res
 for step in range(18):
  gains=[]
  for i in range(T):
   Q,res=fit(i); R=Fs[i]-Q@(Q.T@Fs[i]); R=R.reshape(N,M,2); a=np.sum(R[:,:,0]**2,axis=0)+1e-10; b=np.sum(R[:,:,0]*R[:,:,1],axis=0); c=np.sum(R[:,:,1]**2,axis=0)+1e-10; u=np.einsum('nm,n->m',R[:,:,0],res); v=np.einsum('nm,n->m',R[:,:,1],res)
   gain=(c*u*u-2*b*u*v+a*v*v)/np.maximum(a*c-b*b,1e-12)/(N*T); gain[list(active[i])]=0; gains.append(gain)
  gains=np.array(gains); net=gains-2*lam; score=np.maximum(net,0).sum(axis=0)-lam*(D-1)*np.array([j not in group for j in range(M)])
  j=int(np.argmax(score));
  if score[j]<=1e-10:break
  for i in np.flatnonzero(net[:,j]>0): active[i].add(j);group.setdefault(j,set()).add(i)
 # Backward cleanup, including deleting an entire shared primitive.
 for _ in range(3):
  changed=False
  for j in list(group):
   g=list(group[j]); losses=[]
   for i in g:
    _,r=fit(i); old=r@r; active[i].remove(j); _,r=fit(i); active[i].add(j); losses.append((r@r-old)/(N*T))
   if sum(losses)<lam*(D-1+2*len(g)):
    for i in g:active[i].remove(j)
    del group[j];changed=True
   else:
    for i,l in zip(g,losses):
     if l<2*lam and len(group[j])>1:active[i].remove(j);group[j].remove(i);changed=True
  if not changed:break
 ws=[]
 for i in range(T):
  cols=[2*j+k for j in sorted(active[i]) for k in range(2)]; ws.append(ridge(np.column_stack([Bs[i],Fs[i][:,cols]]),y[i]))
 return active,group,ws

def overlap_eval(model,X,V):
 active,group,ws=model; out=[]
 for i in range(T):
  cols=[2*j+k for j in sorted(active[i]) for k in range(2)]; out.append(np.column_stack([base(X[i]),features(X[i],V)[:,cols]])@ws[i])
 return np.array(out),T*(D+1)+(D-1)*len(group)+2*sum(map(len,active))

def run(seed,kind,noise):
 sets,truth,Vtrue,A=make(seed,kind,noise); X,y,_=sets[0]; Xv,yv,_=sets[1]; Xt,_,yt=sets[2]; C=[]
 for i in range(T):
  Z=np.column_stack([base(X[i]),basis(X[i])]); b=ridge(Z,y[i],.025);C.append(cov_from_coef(b[D+1:]))
 Ps=[]
 for c in C:
  U=eig(c)[:,:2];Ps.append(U@U.T)
 opts=fit_partition(X,y,C,Ps); V=candidates(C,Ps); rows=[]
 for method in ('independent','forced','partition','overlap'):
  best=None
  for lam in PEN:
   if method=='overlap':
    mod=overlap_path(X,y,V,lam); pv,p=overlap_eval(mod,Xv,V)
   else:mod=partition_models(opts,lam,method);pv,p=partition_eval(mod,Xv)
   loss=np.mean((pv-yv)**2)
   if best is None or loss<best[0]:best=(loss,lam,mod,p)
  val,lam,mod,p=best
  if method=='overlap':
   pt,_=overlap_eval(mod,Xt,V); active,g,ws=mod; groups_found=list(g.values()); overlaps=sum(len(a)>1 for a in active); # exact membership + direction recovery
   recovered=sum(any(set(t)==g[j] and abs(V[:,j]@Vtrue[:,k])>.85 for j in g) for k,t in enumerate(truth)); detail=';'.join(','.join(map(str,sorted(v))) for v in g.values())
  else:
   pt,_=partition_eval(mod,Xt); overlaps=0; recovered=-1; detail=';'.join(','.join(map(str,GROUPS[m-1]))+':'+str(z[2].shape[1]) for m,z in mod)
  rmse=np.sqrt(np.mean((pt-yt)**2)); target=np.sqrt(np.mean((pt[1]-yt[1])**2));rows.append([seed,kind,noise,method,lam,p,rmse,target,val,overlaps,recovered,detail])
 return rows
if __name__=='__main__':
 nseeds=int(sys.argv[1]) if len(sys.argv)>1 else 6
 path='/mnt/data/overlap_tensor_hasse.tsv'
 with open(path,'w') as f:
  wr=csv.writer(f,delimiter='\t');wr.writerow('seed kind noise method lambda parameters rmse context1_rmse val_mse overlapping_contexts recovered_groups groups'.split());f.flush()
  for seed in range(nseeds):
   for kind in ('shared','overlap','disjoint','different'):
    for noise in (.3,1.5):
     wr.writerows(run(seed,kind,noise));f.flush(); print(seed,kind,noise,flush=True)
