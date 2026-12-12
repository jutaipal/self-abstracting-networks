import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np, torch, itertools as it, csv, argparse
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
def truth(x):
 z=np.column_stack([x[:,0]+.6*x[:,1]+.3,x[:,2]-.5*x[:,3]-.1,x[:,0]-x[:,2]+.5*x[:,4]+.2,x[:,5]+.5*x[:,6]-1.5,x[:,1]-x[:,7]-1.7]);return np.maximum(z,0)@np.array([1.4,-1.2,.9,2.4,-2.8]),(z[:,3:]>0).any(1)
def act(x,u):return np.maximum(x@u.T,0)
def fit(A,y):
 a=A.mean(0);m=y.mean();B=A-a;w=np.linalg.solve(B.T@B+1e-7*np.eye(len(a)),B.T@(y-m));b=m-a@w;return np.mean((y-A@w-b)**2),w,b
torch.set_num_threads(1)
def unpack(n):
 u=np.column_stack([n[0].weight.detach().numpy(),n[0].bias.detach().numpy()]).astype(float);v=n[2].weight.detach().numpy()[0].astype(float);b=float(n[2].bias.detach()[0]);norm=np.linalg.norm(u,axis=1).clip(1e-10);return u/norm[:,None],v*norm,b
def init(d,k,seed):
 torch.manual_seed(seed);return unpack(torch.nn.Sequential(torch.nn.Linear(d,k),torch.nn.ReLU(),torch.nn.Linear(k,1)))
def wake(state,X,y,steps):
 u,v,b=state;n=torch.nn.Sequential(torch.nn.Linear(X.shape[1],len(u)),torch.nn.ReLU(),torch.nn.Linear(len(u),1))
 with torch.no_grad():
  n[0].weight.copy_(torch.tensor(u[:,:-1]));n[0].bias.copy_(torch.tensor(u[:,-1]));n[2].weight.copy_(torch.tensor(v[None,:]));n[2].bias.fill_(b)
 X=torch.tensor(X,dtype=torch.float32);y=torch.tensor(y,dtype=torch.float32);opt=torch.optim.Adam(n.parameters(),lr=.012)
 for _ in range(steps):
  opt.zero_grad();loss=(n(X)[:,0]-y).square().mean();loss.backward();opt.step()
 return unpack(n)
def grow(state,rng,n=4):
 u,v,b=state;k=min(n,24-len(u));a=rng.normal(size=(k,u.shape[1]));a[:,-1]*=.5;a/=np.linalg.norm(a,axis=1)[:,None];return np.vstack([u,a]),np.r_[v,np.zeros(k)],b
def sleep(state,R,lam,method,rng):
 u,v,b=state;y=act(R,u)@v+b;A=act(R,u);loss=0.;moves=[]
 while len(u)>2:
  k=len(u);centered=A-A.mean(0);norm=np.linalg.norm(centered,axis=0).clip(1e-10);S=abs((centered/norm).T@(centered/norm));pairs=list(it.combinations(range(k),2))
  if method=='random':rng.shuffle(pairs)
  else:pairs.sort(key=lambda t:S[t[0],t[1]],reverse=True)
  groups=[(i,) for i in range(k)]
  if method!='prune':
   groups+=pairs[:10];triples=[]
   for i,j in pairs[:5]:
    others=[q for q in range(k) if q not in (i,j)];q=int(rng.choice(others)) if method=='random' else max(others,key=lambda q:S[i,q]+S[j,q]);t=tuple(sorted((i,j,q)))
    if t not in triples:triples.append(t)
   groups+=triples
  best=None
  for g in groups:
   keep=np.array([i for i in range(k) if i not in g],int);B=A[:,keep];gu=u[list(g)];a=abs(v[list(g)])+1e-8
   if len(g)==1:parents=[np.empty((0,u.shape[1]))]
   else:
    avg=a@gu;avg/=max(np.linalg.norm(avg),1e-10);_,_,vh=np.linalg.svd(gu*np.sqrt(a[:,None]),full_matrices=False);pc=vh[0];pc*=1 if pc@avg>=0 else -1;parents=[avg[None,:],pc[None,:]]
    if len(g)==3:
     for j in range(3):
      ii=[i for i in range(3) if i!=j];t=a[ii]@gu[ii];t/=max(np.linalg.norm(t),1e-10);parents.append(np.stack([t,gu[j]]))
   for p in parents:
    if len(keep)+len(p)<2:continue
    A1=np.column_stack([B,act(R,p)]);l,v1,b1=fit(A1,y);score=l+lam*A1.shape[1]
    if best is None or score<best[0]:best=(score,l,v1,b1,np.vstack([u[keep],p]),A1,g,len(p))
  if best is None or best[0]>=loss+lam*k-1e-9:break
  _,loss,v,b,u,A,g,np_=best;moves.append((k,len(u),len(g),np_,loss))
 return (u,v,b),moves
def run(nseeds=4):
 rows=[];trace=[]
 for ds,noise in [('synthetic',.3),('synthetic',1.),('diabetes',0)]:
  for seed in range(nseeds):
   rng=np.random.default_rng(seed)
   if ds=='synthetic':
    x=rng.normal(size=(180,8));xt=rng.normal(size=(4000,8));y,_=truth(x);y+=rng.normal(0,noise,len(y));yt,rare=truth(xt)
   else:
    data=load_diabetes();x,xt,y,yt=train_test_split(data.data,data.target,test_size=.3,random_state=seed);rare=None
   xm=x.mean(0);xs=x.std(0).clip(1e-10);x=(x-xm)/xs;xt=(xt-xm)/xs;ym=y.mean();ys=y.std();y=(y-ym)/ys;yt=(yt-ym)/ys
   Xt=np.column_stack([xt,np.ones(len(xt))]);cov=np.cov(x.T)+1e-5*np.eye(x.shape[1]);replays=[np.column_stack([rng.multivariate_normal(np.zeros(x.shape[1]),cov,size=256),np.ones(256)]) for _ in range(4)]
   start=init(x.shape[1],24,seed);base=start
   def record(method,lam,state):
    u,v,b=state;err=(act(Xt,u)@v+b-yt)*ys;rows.append((ds,noise,seed,method,lam,len(u),np.sqrt(np.mean(err**2)),np.sqrt(np.mean(err[rare]**2)) if rare is not None else np.nan))
   for i in range(4):base=wake(base,x,y,120)
   record('ordinary',0,base)
   small=init(x.shape[1],8,seed)
   for i in range(4):small=wake(small,x,y,120)
   record('fixed8',0,small)
   for lam in [.001,.003,.01]:
    for method in ('post','alternate','alternate_prune','alternate_random'):
     state=base if method=='post' else start;rr=np.random.default_rng(seed+12345)
     for i in range(4):
      if method!='post':
       if i:state=grow(state,rr)
       state=wake(state,x,y,120)
      state,moves=sleep(state,replays[i],lam,{'alternate_prune':'prune','alternate_random':'random'}.get(method,'hasse'),rr)
      trace.extend((ds,noise,seed,method,lam,i,*m) for m in moves)
     record(method,lam,state)
   print(ds,noise,seed,flush=True)
   for fn,header,data in [('hasse_wake_sleep.tsv','dataset noise seed method lambda units test_rmse rare_rmse',rows),('hasse_wake_sleep_trace.tsv','dataset noise seed method lambda cycle old_units new_units group_size parents replay_mse',trace)]:
    with open('/mnt/data/'+fn,'w') as f:w=csv.writer(f,delimiter='\t');w.writerow(header.split());w.writerows(data)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=4);run(p.parse_args().seeds)
