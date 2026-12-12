import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np, torch, csv, argparse
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
torch.set_num_threads(1)
# 0=relu, 1=square, 2=linear; state=(affine directions, coefficients, intercept, types)
def normstate(u,v,b,t):
 n=np.linalg.norm(u,axis=1).clip(1e-8);return u/n[:,None],v*n**np.where(t==1,2,1),b,t
def init(d,k,rng,mixed=False):
 u=rng.normal(size=(k,d+1));u[:,-1]*=.35;t=np.zeros(k,int)
 if mixed:t[k//2:]=1
 return normstate(u,np.zeros(k),0.,t)
def act(x,u,t):
 z=x@u[:,:-1].T+u[:,-1];return np.where(t==0,np.maximum(z,0),np.where(t==1,z*z,z))
def pred(s,x):
 u,v,b,t=s;return act(x,u,t)@v+b
def wake(s,x,y,steps):
 u,v,b,t=s;U=torch.nn.Parameter(torch.tensor(u,dtype=torch.float32));V=torch.nn.Parameter(torch.tensor(v,dtype=torch.float32));B=torch.nn.Parameter(torch.tensor(b,dtype=torch.float32));T=torch.tensor(t);X=torch.tensor(x,dtype=torch.float32);Y=torch.tensor(y,dtype=torch.float32);opt=torch.optim.Adam([U,V,B],lr=.012)
 for _ in range(steps):
  opt.zero_grad();z=X@U[:,:-1].T+U[:,-1];A=torch.where(T==0,z.relu(),torch.where(T==1,z.square(),z));loss=(A@V+B-Y).square().mean();loss.backward();opt.step()
 return normstate(U.detach().numpy().astype(float),V.detach().numpy().astype(float),float(B.detach()),t)
def grow(s,rng,n=6):
 u,v,b,t=s;a,w,_,q=init(u.shape[1]-1,min(n,24-len(u)),rng);return np.vstack([u,a]),np.r_[v,w],b,np.r_[t,q]
def lift(x,y):
 # Polynomial projection of teacher outputs, followed by eigenvector extraction.
 d=x.shape[1];i,j=np.triu_indices(d);P=np.column_stack([np.ones(len(x)),x,x[:,i]*x[:,j]]);c=np.linalg.solve(P.T@P+1e-4*np.eye(P.shape[1]),P.T@y);Q=np.zeros((d,d));Q[i,j]=c[1+d:];Q=(Q+Q.T)/2
 eig,V=np.linalg.eigh(Q);order=np.argsort(-abs(eig));u=np.column_stack([V[:,order].T,np.zeros(d)]);a=c[1:1+d];a=a/max(np.linalg.norm(a),1e-12);return np.vstack([u,np.r_[a,0]]),np.r_[np.ones(d,int),2]
def fit(A,y,ids):
 B=A[:,ids];m=B.mean(0);C=B-m;yc=y-y.mean();w=np.linalg.solve(C.T@C+1e-6*np.eye(len(ids)),C.T@yc);b=y.mean()-m@w;r=y-B@w-b;return np.mean(r*r),w,b,r
def select(A,y,lam,cost):
 m=A.mean(0);Ac=A-m;ym=y.mean();yc=y-ym;G=Ac.T@Ac;h=Ac.T@yc;yy=yc@yc;N=len(y);norms=G.diagonal().clip(1e-12)
 def fast(ids):
  if not ids:return yy/N,np.empty(0),ym
  j=np.array(ids,int);g=G[np.ix_(j,j)];a=h[j];w=np.linalg.solve(g+1e-6*np.eye(len(j)),a);return (yy-2*a@w+w@g@w)/N,w,ym-m[j]@w
 ids=[];loss,w,b=fast(ids);score=loss;remaining=set(range(A.shape[1]))
 while remaining and len(ids)<24:
  if ids:
   Q=np.linalg.qr(Ac[:,ids],mode='reduced')[0];n=(norms-np.sum((Q.T@Ac)**2,axis=0)).clip(1e-12)
  else:n=norms
  r=yc-Ac[:,ids]@w;gain=(r@Ac)**2/n/N-lam*cost;j=max(remaining,key=lambda q:gain[q]);trial=ids+[j];l,v,c=fast(trial);s=l+lam*cost[trial].sum()
  if s>=score-1e-10:break
  ids=trial;remaining.remove(j);loss,w,b,score=l,v,c,s
 for _ in range(2):
  best=(score,ids,loss,w,b)
  for a in range(len(ids)):
   keep=ids[:a]+ids[a+1:]
   for j in [-1]+sorted(remaining):
    trial=keep+([j] if j>=0 else []);l,v,c=fast(trial);s=l+lam*cost[trial].sum()
    if s<best[0]-1e-10:best=(s,trial,l,v,c)
  if best[0]>=score-1e-10:break
  score,ids,loss,w,b=best;remaining=set(range(A.shape[1]))-set(ids)
 return ids,loss,w,b,y-A[:,ids]@w-b
def sleep(s,R,lam,primitive):
 u,v,b,t=s;y=pred(s,R);old=len(u);A=act(R,u,t)
 if primitive:
  p,q=lift(R,y);u=np.vstack([u,p]);t=np.r_[t,q];A=act(R,u,t)
 cost=np.where(t==2,u.shape[1]-1,u.shape[1]+1)/(u.shape[1]+1);ids,l,v,b,r=select(A,y,lam,cost)
 if primitive:
  p,q=lift(R,r);u=np.vstack([u,p]);t=np.r_[t,q];A=act(R,u,t);cost=np.where(t==2,u.shape[1]-1,u.shape[1]+1)/(u.shape[1]+1);ids,l,v,b,r=select(A,y,lam,cost)
 return (u[ids],v,b,t[ids]),(old,len(ids),sum(i>=old for i in ids),l)
def truth(x,kind):
 z1=(x[:,0]+.6*x[:,1])/np.sqrt(1.36);z2=(x[:,2]-.5*x[:,3])/np.sqrt(1.25);r1=x[:,5]+.5*x[:,6]-1.5;r2=x[:,1]-x[:,7]-1.7
 if kind=='quadratic':g=1.1*(z1*z1-1)-.8*(z2*z2-1)+.65*x[:,4]
 else:g=1.4*np.maximum(z1+.3,0)-1.2*np.maximum(z2-.1,0)+.9*np.maximum(x[:,0]-x[:,2]+.5*x[:,4]+.2,0)
 return g+2.4*np.maximum(r1,0)-2.8*np.maximum(r2,0),(r1>0)|(r2>0)
def run(nseeds,steps):
 rows=[];trace=[]
 if os.environ.get("RESUME"):
  for name,target in [("wake_sleep_primitives.tsv",rows),("wake_sleep_primitives_trace.tsv",trace)]:
   with open(os.path.join(os.path.dirname(__file__),name)) as f: target.extend(list(csv.reader(f,delimiter="\t"))[1:])
 done={(r[0],float(r[1]),int(r[2])) for r in rows}
 for ds,noise in [('quadratic',.3),('quadratic',1.),('hinge',.3),('hinge',1.),('diabetes',0)]:
  for seed in range(nseeds):
   if (ds,noise,seed) in done:continue
   rng=np.random.default_rng(seed+100)
   if ds=='diabetes':
    data=load_diabetes();x,xt,y,yt=train_test_split(data.data,data.target,test_size=.3,random_state=seed);rare=None
   else:
    x=rng.normal(size=(180,8));xt=rng.normal(size=(4000,8));y,_=truth(x,ds);y+=rng.normal(0,noise,len(y));yt,rare=truth(xt,ds)
   xm=x.mean(0);xs=x.std(0).clip(1e-8);x=(x-xm)/xs;xt=(xt-xm)/xs;ym=y.mean();ys=y.std();y=(y-ym)/ys;yt=(yt-ym)/ys;cov=np.cov(x.T)+1e-5*np.eye(x.shape[1]);Rs=[rng.multivariate_normal(np.zeros(x.shape[1]),cov,size=512) for _ in range(4)]
   def record(method,lam,s):
    u,v,b,t=s;err=(pred(s,xt)-yt)*ys;rows.append((ds,noise,seed,method,lam,len(t),sum(t==1),sum(t==2),int(1+np.where(t==2,x.shape[1],x.shape[1]+2).sum()),np.sqrt(np.mean(err**2)),np.sqrt(np.mean(err[rare]**2)) if rare is not None else np.nan))
   start=init(x.shape[1],24,np.random.default_rng(seed));base=start
   for i in range(4):base=wake(base,x,y,steps)
   record('ordinary24',0,base)
   for method,k,mixed in [('fixed8',8,False),('fixed_mixed8',8,True),('fixed_mixed24',24,True)]:
    s=init(x.shape[1],k,np.random.default_rng(seed),mixed)
    for i in range(4):s=wake(s,x,y,steps)
    record(method,0,s)
   for lam in [.003,.01]:
    for method in ['prune_sleep','primitive_sleep','primitive_post']:
     s=base if method=='primitive_post' else start;rr=np.random.default_rng(seed+200)
     for i in range(4):
      if method!='primitive_post':
       if i:s=grow(s,rr)
       s=wake(s,x,y,steps)
      s,info=sleep(s,Rs[i],lam,method!='prune_sleep');trace.append((ds,noise,seed,method,lam,i,*info))
     record(method,lam,s)
   ridge=Ridge(alpha=1).fit(x,y);e=(ridge.predict(xt)-yt)*ys;rows.append((ds,noise,seed,'ridge',0,0,0,0,x.shape[1]+1,np.sqrt(np.mean(e**2)),np.sqrt(np.mean(e[rare]**2)) if rare is not None else np.nan))
   for name,h,r in [('wake_sleep_primitives.tsv','dataset noise seed method lambda units square linear parameters test_rmse rare_rmse',rows),('wake_sleep_primitives_trace.tsv','dataset noise seed method lambda cycle old_units new_units invented replay_mse',trace)]:
    with open(os.path.join(os.path.dirname(__file__),name),'w') as f:w=csv.writer(f,delimiter='\t');w.writerow(h.split());w.writerows(r)
   print(ds,noise,seed,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);p.add_argument('--steps',type=int,default=120);a=p.parse_args();run(a.seeds,a.steps)
