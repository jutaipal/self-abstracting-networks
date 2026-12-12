"""Affine-aligned vs ordinary activation sharing, with identical replay refinement.
Run: python wake_sleep_affine_shapes.py SEED. Results accumulate by seed.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import numpy as np, torch, pandas as pd, sys
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
torch.set_num_threads(1)
K=np.linspace(-2,2,9); H=len(K)+1; N=6; kn=torch.tensor(K,dtype=torch.float32)
def basis(z):return np.concatenate([z[...,None],np.maximum(z[...,None]-K,0)],axis=-1)
def pred(s,x):
 u,p,a,g,b=s;return (np.einsum('nih,ih->ni',basis(x@u[:,:-1].T+u[:,-1]),p[g])*a).sum(1)+b
def params(s):
 u,p,a,g,b=s;return u.size+p.size+len(a)-len(p)+1

def train(s,x,y,steps,lr=.012):
 u,p,a,g,b=s;U,P,A,B=[torch.nn.Parameter(torch.tensor(v,dtype=torch.float32)) for v in (u,p,a,b)];G=torch.tensor(g);X=torch.tensor(x,dtype=torch.float32);Y=torch.tensor(y,dtype=torch.float32);opt=torch.optim.Adam([U,P,A,B],lr=lr)
 for _ in range(steps):
  opt.zero_grad();z=X@U[:,:-1].T+U[:,-1];c=P[G];v=z*c[:,0]+(torch.relu(z[:,:,None]-kn)*c[None,:,1:]).sum(-1);loss=((v*A).sum(1)+B-Y).square().mean();loss.backward();opt.step()
 return tuple(v.detach().numpy().astype(float) for v in [U,P,A])+(g,float(B.detach()))
def aligned(s,R,i,j,affine):
 u,p,a,g,b=s;u=u.copy();a=a.copy();g=g.copy();idx=np.where(g==j)[0];z=(R@u[idx,:-1].T+u[idx,-1]).ravel();w=np.tile(a[idx]**2,len(R));order=np.argsort(z);cum=np.cumsum(w[order]);z=np.interp((np.arange(48)+.5)/48*cum[-1],cum,z[order]);f=basis(z)@p[j];fm=f.mean();f0=f-fm
 scales=np.r_[np.linspace(.5,2,7),-np.linspace(.5,2,7)] if affine else [1.];shifts=np.linspace(-1.5,1.5,13) if affine else [0.]
 bb,cc=np.meshgrid(scales,shifts,indexing='ij');bb=bb.ravel();cc=cc.ravel();v=basis(z[:,None]*bb+cc)@p[i];vm=v.mean(0);v-=vm;var=(v*v).mean(0);cov=f0@v/len(z);amp=cov/np.maximum(var,1e-10);err=(f0*f0).mean()-cov*amp;k=np.argmin(err);offset=fm-amp[k]*vm[k]
 u[idx]*=bb[k];u[idx,-1]+=cc[k];b+=offset*a[idx].sum();a[idx]*=amp[k];g[idx]=i;g[g>j]-=1;p=np.delete(p,j,0)
 return (u,p,a,g,b),float(err[k]*np.sum(s[2][idx]**2)),float(bb[k]),float(cc[k])
def sleep(s,R,lam,affine,cycle,trace,key):
 y=pred(s,R);best=s;obj=lam*params(s);merges=0
 while len(best[1])>1:
  candidate=None
  for i in range(len(best[1])):
   for j in range(i+1,len(best[1])):
    t,e,scale,shift=min([aligned(best,R,i,j,affine),aligned(best,R,j,i,affine)],key=lambda v:v[1]);t=train(t,R,y,25,.006);mse=np.mean((pred(t,R)-y)**2);score=mse+lam*params(t)
    if score<obj-1e-8 and (candidate is None or score<candidate[0]):candidate=score,t,mse,scale,shift
  if candidate is None:break
  obj,best,mse,scale,shift=candidate;merges+=1;trace.append((*key,cycle,merges,params(best),len(best[1]),mse,scale,shift))
 return best

def truth(x,kind):
 z=x[:,[0,2,4,6]]+.55*x[:,[1,3,5,7]];z/=np.sqrt(1+.55**2)
 f=lambda q: np.sin(1.7*q)+.3*np.tanh(2*q)
 h=lambda q: np.exp(-1.3*(q-.4)**2)
 if kind=='shared':g=1.6*f(z[:,0]) -1.2*f(-.65*z[:,1]+.9)+1.4*h(z[:,2])-.9*h(1.6*z[:,3]-.7)
 else:g=1.6*f(z[:,0])-1.2*np.tanh(2*z[:,1])+1.4*h(z[:,2])-.9*np.cos(2.5*z[:,3])
 r=x[:,0]-.7*x[:,7]-2.;q=x[:,3]+.5*x[:,4]-1.8
 return g+2.4*np.maximum(r,0)-2.5*np.maximum(q,0),(r>0)|(q>0)
def run(seed,ds,noise):
 rows=[];trace=[];rng=np.random.default_rng(seed+300)
 if ds=='diabetes':
  data=load_diabetes();x,xt,y,yt=train_test_split(data.data,data.target,test_size=.3,random_state=seed);rare=None
 else:
  x=rng.normal(size=(350,8));xt=rng.normal(size=(4000,8));y,_=truth(x,ds);y+=rng.normal(0,noise,len(y));yt,rare=truth(xt,ds)
 xm=x.mean(0);xs=x.std(0);x=(x-xm)/xs;xt=(xt-xm)/xs;ym=y.mean();ys=y.std();y=(y-ym)/ys;yt=(yt-ym)/ys;d=x.shape[1]
 u=rng.normal(size=(N,d+1));u[:,-1]*=.3;u/=np.linalg.norm(u[:,:-1],axis=1)[:,None];p=rng.normal(0,.05,(N,H));start=(u,p,np.ones(N),np.arange(N),0.)
 base=train(start,x,y,240);R=[rng.multivariate_normal(np.zeros(d),np.cov(x.T)+1e-5*np.eye(d),256) for _ in range(2)]
 def rec(name,s,lam):
  e=(pred(s,xt)-yt)*ys;rows.append((ds,noise,seed,name,lam,params(s),len(s[1]),np.sqrt(np.mean(e**2)),np.sqrt(np.mean(e[rare]**2)) if rare is not None else np.nan))
 rec('independent',train(train(base,x,y,120),x,y,120),0.)
 for lam in [.0004,.0015]:
  for name in ['direct','affine']:
   s=base
   for i in range(2):
    s=sleep(s,R[i],lam,name=='affine',i,trace,(ds,noise,seed,name,lam));s=train(s,x,y,120)
   rec(name,s,lam)
 e=(Ridge(alpha=1).fit(x,y).predict(xt)-yt)*ys;rows.append((ds,noise,seed,'ridge',0.,d+1,0,np.sqrt(np.mean(e**2)),np.sqrt(np.mean(e[rare]**2)) if rare is not None else np.nan))
 for name,data,cols in [('shapes',rows,'dataset noise seed method lambda parameters shapes rmse rare_rmse'),('trace',trace,'dataset noise seed method lambda cycle merge parameters shapes replay_mse scale shift')]:
  path='/mnt/data/wake_sleep_affine_'+name+'.tsv';pd.DataFrame(data,columns=cols.split()).to_csv(path,sep='\t',mode='a',header=not os.path.exists(path),index=False)
 print(ds,noise,seed,flush=True)
if __name__=='__main__':
 for seed in range(int(sys.argv[1]),int(sys.argv[1])+int(sys.argv[2])):
  for ds,noise in [('shared',.3),('shared',1.),('different',.3),('diabetes',0.)]:run(seed,ds,noise)
