import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np, torch, pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from wake_sleep_primitives import init as oldinit, lift
import sys
K=np.arange(-1.5,1.51,.5); H=8
torch.set_num_threads(1)
# unit: affine direction, type (0 relu, 1 square, 2 spline), shape coefficients

def init(d,n,rng,t=0):
 u,_,_,_=oldinit(d,n,rng);return [(a,t,np.zeros(H if t==2 else 1)) for a in u]
def basis(x,u,t):
 z=x@u[:-1]+u[-1]
 return np.maximum(z,0)[:,None] if t==0 else (z*z)[:,None] if t==1 else np.column_stack([z,np.maximum(z[:,None]-K,0)])
def pred(s,x):return sum((basis(x,u,t)@c for u,t,c in s[0]),np.zeros(len(x)))+s[1]
def cost(u,t):return len(u)+(H if t==2 else 1)
def wake(s,x,y,steps):
 units,b=s
 if not units:return s
 U=torch.nn.Parameter(torch.tensor(np.stack([u for u,t,c in units]),dtype=torch.float32));C=torch.nn.Parameter(torch.tensor(np.stack([np.pad(c,(0,H-len(c))) for u,t,c in units]),dtype=torch.float32));B=torch.nn.Parameter(torch.tensor(b,dtype=torch.float32));T=torch.tensor([t for u,t,c in units]);X=torch.tensor(x,dtype=torch.float32);Y=torch.tensor(y,dtype=torch.float32);kn=torch.tensor(K,dtype=torch.float32);opt=torch.optim.Adam([U,C,B],lr=.012)
 for _ in range(steps):
  opt.zero_grad();z=X@U[:,:-1].T+U[:,-1];a=z*C[:,0]+(torch.relu(z[:,:,None]-kn)*C[None,:,1:]).sum(-1);a=torch.where(T==0,z.relu()*C[:,0],torch.where(T==1,z.square()*C[:,0],a));loss=(a.sum(1)+B-Y).square().mean();loss.backward();opt.step()
 return ([(u.astype(float),t,c[:len(old)].astype(float)) for u,(_,t,old),c in zip(U.detach().numpy(),units,C.detach().numpy())],float(B.detach()))
def directions(s,x,rng,random):
 g=np.zeros_like(x)
 for u,t,c in s[0]:
  z=x@u[:-1]+u[-1];a=(z>0)*c[0] if t==0 else 2*z*c[0] if t==1 else c[0]+(z[:,None]>K)@c[1:];g+=a[:,None]*u[:-1]
 _,v=np.linalg.eigh(g.T@g);p,_=lift(x,pred(s,x));top=sorted(s[0],key=lambda q:np.std(basis(x,q[0],q[1])@q[2]),reverse=True)[:4];a=np.vstack([v[:,::-1][:,:4].T,p[:4,:-1],*[u[:-1] for u,t,c in top]])
 if random:a=rng.normal(size=a.shape)
 return a/np.linalg.norm(a,axis=1).clip(1e-9)[:,None]
def sleep(s,R,lam,mode,rng):
 y=pred(s,R);units=list(s[0]);old=len(units);d=R.shape[1]
 if mode!='prune':
  for a in directions(s,R,rng,mode=='random_shape'):
   for t in ([0,1] if mode=='fixed' else [2]):units.append((np.r_[a,0.],t,np.zeros(H if t==2 else 1)))
 if not units:return s,(0,0,0,0,0)
 A=[basis(R,u,t) for u,t,c in units];mu=[a.mean(0) for a in A];B=np.column_stack([a-m for a,m in zip(A,mu)]);groups=np.split(np.arange(B.shape[1]),np.cumsum([a.shape[1] for a in A])[:-1]);yc=y-y.mean();n=len(y);G=B.T@B;h=B.T@yc;yy=yc@yc;pen=np.array([cost(u,t)/(d+2)*lam for u,t,c in units]);ids=[]
 def fit(ids):
  if not ids:return yy/n,np.empty(0)
  j=np.concatenate([groups[i] for i in ids]);g=G[np.ix_(j,j)];a=h[j];c=np.linalg.solve(g+1e-5*np.eye(len(j)),a);return (yy-2*a@c+c@g@c)/n,c
 def obj(ids):return fit(ids)[0]+pen[ids].sum()
 score=obj(ids)
 for _ in range(24):
  cand=[ids+[i] for i in range(len(units)) if i not in ids]
  if not cand:break
  j=min(cand,key=obj);val=obj(j)
  if val>=score-1e-9:break
  ids,score=j,val
 for _ in range(2):
  rem=[i for i in range(len(units)) if i not in ids];cand=[ids[:i]+ids[i+1:]+([j] if j>=0 else []) for i in range(len(ids)) for j in [-1]+rem]
  if not cand:break
  j=min(cand,key=obj);val=obj(j)
  if val>=score-1e-9:break
  ids,score=j,val
 l,c=fit(ids);out=[];b=y.mean();p=0
 for i in ids:
  u,t,_=units[i];a=c[p:p+A[i].shape[1]];p+=len(a);out.append((u,t,a));b-=mu[i]@a
 return (out,b),(old,len(out),sum(i>=old for i in ids),sum(t==2 for u,t,c in out),l)
def truth(x,kind):
 z=(x[:,0]+.7*x[:,1])/np.sqrt(1.49);w=(x[:,2]-.5*x[:,3])/np.sqrt(1.25);r=x[:,5]+.5*x[:,6]-1.5;q=x[:,1]-x[:,7]-1.7
 g=1.6*np.sin(1.7*z)+1.2*np.exp(-1.3*(w-.4)**2)+.55*x[:,4] if kind=='smooth' else 1.1*(z*z-1)-.8*(w*w-1)+.55*x[:,4]
 return g+2.4*np.maximum(r,0)-2.8*np.maximum(q,0),(r>0)|(q>0)
def run(seeds,steps):
 rows=[];trace=[]
 for ds,noise in [('smooth',.3),('smooth',1.),('quadratic',.3),('diabetes',0)]:
  for seed in range(seeds):
   rng=np.random.default_rng(seed+100)
   if ds=='diabetes':
    data=load_diabetes();x,xt,y,yt=train_test_split(data.data,data.target,test_size=.3,random_state=seed);rare=None
   else:
    x=rng.normal(size=(240,8));xt=rng.normal(size=(4000,8));y,_=truth(x,ds);y+=rng.normal(0,noise,len(y));yt,rare=truth(xt,ds)
   xm=x.mean(0);xs=x.std(0);x=(x-xm)/xs;xt=(xt-xm)/xs;ym=y.mean();ys=y.std();y=(y-ym)/ys;yt=(yt-ym)/ys;cov=np.cov(x.T)+1e-5*np.eye(x.shape[1]);R=[rng.multivariate_normal(np.zeros(x.shape[1]),cov,512) for _ in range(4)];d=x.shape[1]
   def rec(name,s,lam=0):
    e=(pred(s,xt)-yt)*ys;rows.append((ds,noise,seed,name,lam,len(s[0]),sum(t==2 for u,t,c in s[0]),1+sum(cost(u,t) for u,t,c in s[0]),np.sqrt(np.mean(e*e)),np.sqrt(np.mean(e[rare]**2)) if rare is not None else np.nan))
   start=(init(d,24,np.random.default_rng(seed)),0.);base=wake(start,x,y,4*steps);rec('relu24',base)
   for name,k,t in [('relu8',8,0),('direct_spline8',8,2)]:rec(name,wake((init(d,k,np.random.default_rng(seed),t),0.),x,y,4*steps))
   for lam in [.004,.012]:
    for name in ['prune','fixed','learned_shape','random_shape','post_shape']:
     s=base if name=='post_shape' else start;rr=np.random.default_rng(seed+222)
     for i in range(4):
      if name!='post_shape':
       if i:s=(s[0]+init(d,min(6,max(0,24-len(s[0]))),rr),s[1])
       s=wake(s,x,y,steps)
      s,info=sleep(s,R[i],lam,'learned_shape' if name=='post_shape' else name,rr);trace.append((ds,noise,seed,name,lam,i,*info))
     rec(name,s,lam)
   e=(Ridge(alpha=1).fit(x,y).predict(xt)-yt)*ys;rows.append((ds,noise,seed,'ridge',0,0,0,d+1,np.sqrt(np.mean(e*e)),np.sqrt(np.mean(e[rare]**2)) if rare is not None else np.nan))
   pd.DataFrame(rows,columns='dataset noise seed method lambda units spline parameters rmse rare_rmse'.split()).to_csv('/mnt/data/wake_sleep_learned_shapes.tsv',sep='\t',index=False);pd.DataFrame(trace,columns='dataset noise seed method lambda cycle old_units new_units invented spline replay_mse'.split()).to_csv('/mnt/data/wake_sleep_learned_shapes_trace.tsv',sep='\t',index=False);print(ds,noise,seed,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
