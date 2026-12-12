import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np, itertools as it, csv, math
from scipy.linalg import solve
D=6; T=5; N=180; NV=240; NT=2400
LAM=[.0005,.0015,.004,.012]
A3=np.array([a for a in it.product(range(4),repeat=D) if sum(a)==3]); A2=np.array([a for a in it.product(range(3),repeat=D) if sum(a)==2]); AL=np.vstack([A2,A3])
lookup={tuple(a):i for i,a in enumerate(A3)}
ids=np.array([lookup[tuple(np.bincount(j,minlength=D))] for j in it.product(range(D),repeat=3)])
mult=np.array([6/math.prod(math.factorial(int(k)) for k in a) for a in A3])
def h(x):return np.stack([np.ones_like(x),x,(x*x-1)/np.sqrt(2),(x**3-3*x)/np.sqrt(6)],-1)
def poly(x):return np.column_stack([np.ones(len(x)),x,np.prod(h(x)[:,np.arange(D)[None,:],AL],axis=-1)])
def ridge(z,y,l):return solve(z.T@z+l*len(y)*np.eye(z.shape[1]),z.T@y,assume_a='pos')
def make(seed,kind,noise):
 rng=np.random.default_rng(seed); V=np.linalg.qr(rng.normal(size=(D,D)))[0]; c=rng.uniform(.8,1.3,(T,4))*rng.choice([-1,1],(T,4)); c[:,2]*=.9;c[:,3]*=.7
 sets=[]
 for n in (N,NV,NT):
  x=rng.normal(size=(T,n,D)); u=x@V; z=h(u); y=np.zeros((T,n));
  for i in range(T):
   if i in (0,1,2):y[i]+=c[i,0]*z[i,:,0,3]
   if i in (2,3,4):y[i]+=c[i,1]*z[i,:,1,3]
   if i==1:y[i]+=c[i,3]*z[i,:,2,3]
   if kind=='product' and i in (1,2,3):y[i]+=c[i,2]*u[i,:,0]*u[i,:,1]
   if kind=='additive' and i in (1,2,3):y[i]+=c[i,2]*z[i,:,0,2]
  sets.append((x,y+rng.normal(size=y.shape)*noise if n!=NT else y,y))
 return sets,V

def directions(x,y):
 Cs=[]
 for i in range(T):
  b=ridge(poly(x[i]),y[i],.08)[-len(A3):]; B=(b/np.sqrt(mult))[ids].reshape(D,-1);Cs.append(B@B.T)
 vs=[]
 # Candidate subspaces are derived from teacher tensors, not true directions.
 for size in (1,2,5,3,4):
  for g in it.combinations(range(T),size):
   U=np.linalg.eigh(sum(Cs[i] for i in g))[1][:,::-1]
   for v in U[:,:1 if size==1 else 2].T:
    if not vs or max(abs(np.array(vs)@v))<.96:vs.append(v)
 return np.array(vs[:18]).T

def design(x,V,product):
 u=x@V; out=[h(u)[:,:,j] for j in (2,3)]; M=V.shape[1]; keys=[(i,) for _ in range(2) for i in range(M)];
 if product:
  pairs=list(it.combinations(range(M),2)); out.append(np.column_stack([(u[:,i]*u[:,j]-V[:,i]@V[:,j])/np.sqrt(1+(V[:,i]@V[:,j])**2) for i,j in pairs]));keys+=pairs
 return np.column_stack(out),keys

def fit(x,y,V,mode,lam):
 prod=mode!='additive'; F=[design(t,V,prod)[0] for t in x]; keys=design(x[0],V,prod)[1]; M=len(keys); B=[np.column_stack([np.ones(N),t]) for t in x]; active=[[] for _ in range(T)]; used=set(); used_dir=set(); shared=mode!='independent';
 for step in range(75 if mode=="independent" else 15):
  gains=[]
  for i in range(T):
   Q=np.linalg.qr(np.column_stack([B[i],F[i][:,active[i]]]),mode='reduced')[0]; r=y[i]-Q@(Q.T@y[i]); R=F[i]-Q@(Q.T@F[i]); gain=(r@R)**2/np.maximum(np.sum(R*R,axis=0),1e-10)/(N*T);gain[active[i]]=-1e9;gains.append(gain)
  gains=np.array(gains); net=gains-lam
  if shared:
   # All subsets of contexts are implicitly scored by the positive gains.
   cost=np.array([sum(j not in used_dir for j in set(k))*(D-1)+(len(k)==2 and a not in used) for a,k in enumerate(keys)])
   scores=np.maximum(net,0).sum(axis=0)-lam*cost; a=int(np.argmax(scores));
   if scores[a]<=0:break
   for i in np.flatnonzero(net[:,a]>0):active[i].append(a)
   used.add(a);used_dir.update(keys[a])
  else:
   costs=np.array([[sum(j not in {d for a in active[i] for d in keys[a]} for j in set(k))*(D-1)+(len(k)==2) for k in keys] for i in range(T)])
   scores=net-lam*costs;i,a=np.unravel_index(np.argmax(scores),scores.shape)
   if scores[i,a]<=0:break
   active[i].append(a)
 # exact least-squares refit of selected subspace; no test data
 ws=[ridge(np.column_stack([B[i],F[i][:,active[i]]]),y[i],1e-5) for i in range(T)]
 if shared:
  atoms=set(a for l in active for a in l); dirs={j for a in atoms for j in keys[a]}; p=T*(D+1)+(D-1)*len(dirs)+sum(len(keys[a])==2 for a in atoms)+sum(map(len,active))
 else:p=T*(D+1)+sum((D-1)*len({j for a in l for j in keys[a]})+sum(len(keys[a])==2 for a in l)+len(l) for l in active)
 return active,ws,p,keys

def predict(x,V,mode,model):
 active,ws,p,keys=model;return np.array([np.column_stack([np.ones(len(t)),t,design(t,V,mode!='additive')[0][:,active[i]]])@ws[i] for i,t in enumerate(x)])

def run(seed,kind,noise):
 sets,truth=make(seed,kind,noise);x,y,_=sets[0]; xv,yv,_=sets[1];xt,_,yt=sets[2];V=directions(x,y);rows=[]
 for mode in ('additive','independent','compositional','polynomial_ridge'):
  best=None
  for lam in (LAM if mode!='polynomial_ridge' else [.001,.01,.05,.2,1.]):
   if mode=='polynomial_ridge':
    m=[ridge(poly(t),y[i],lam) for i,t in enumerate(x)]; pv=np.array([poly(t)@m[i] for i,t in enumerate(xv)]);p=T*poly(x[0]).shape[1]
   else:m=fit(x,y,V,mode,lam);pv=predict(xv,V,mode,m);p=m[2]
   val=np.mean((pv-yv)**2)
   if best is None or val<best[0]:best=(val,lam,m,p)
  val,lam,m,p=best; recovered=0; memberships=''
  if mode=='polynomial_ridge':pt=np.array([poly(t)@m[i] for i,t in enumerate(xt)])
  else:
   pt=predict(xt,V,mode,m);active,_,_,keys=m
   if kind=='product':
    for i in (1,2,3):
     recovered+=any(len(keys[a])==2 and max(min(abs(V[:,keys[a][0]]@truth[:,0]),abs(V[:,keys[a][1]]@truth[:,1])),min(abs(V[:,keys[a][1]]@truth[:,0]),abs(V[:,keys[a][0]]@truth[:,1])))>.85 for a in active[i])
   memberships=';'.join(','.join(str(i) for i in range(T) if a in active[i]) for a in sorted(set(a for l in active for a in l)) if len(keys[a])==2)
  rows.append([seed,kind,noise,mode,lam,p,np.sqrt(np.mean((pt-yt)**2)),np.sqrt(np.mean((pt[1]-yt[1])**2)),recovered,memberships,val,V.shape[1]])
 return rows
if __name__=='__main__':
 import sys
 with open('/mnt/data/compositional_hasse.tsv','w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow('seed kind noise method lambda parameters rmse context1_rmse recovered_product_contexts product_memberships validation_mse directions'.split())
  for seed in range(int(sys.argv[1]) if len(sys.argv)>1 else 6):
   for kind in ('product','additive'):
    for noise in (.3,1.5):
     w.writerows(run(seed,kind,noise));f.flush();print(seed,kind,noise,flush=True)
