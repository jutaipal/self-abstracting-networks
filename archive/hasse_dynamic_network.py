import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np, torch, itertools as it, csv
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
torch.set_num_threads(1)
def truth(x):
 z=np.column_stack([x[:,0]+.6*x[:,1]+.3,x[:,2]-.5*x[:,3]-.1,x[:,0]-x[:,2]+.5*x[:,4]+.2,x[:,5]+.5*x[:,6]-1.5,x[:,1]-x[:,7]-1.7]);return np.maximum(z,0)@np.array([1.4,-1.2,.9,2.4,-2.8]),(z[:,3:]>0).any(1)
def train(x,y,seed):
 torch.manual_seed(seed);X=torch.tensor(x,dtype=torch.float32);Y=torch.tensor(y,dtype=torch.float32);net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],24),torch.nn.ReLU(),torch.nn.Linear(24,1));opt=torch.optim.Adam(net.parameters(),lr=.015)
 for _ in range(500):
  opt.zero_grad();loss=(net(X)[:,0]-Y).square().mean();loss.backward();opt.step()
 u=np.column_stack([net[0].weight.detach().numpy(),net[0].bias.detach().numpy()]).astype(float);v=net[2].weight.detach().numpy()[0].astype(float);b=float(net[2].bias.detach()[0]);norm=np.linalg.norm(u,axis=1).clip(1e-10);return u/norm[:,None],v*norm,b
def act(x,u):return np.maximum(x@u.T,0)
def fit(A,y):
 a=A.mean(0);m=y.mean();B=A-a;w=np.linalg.solve(B.T@B+1e-7*np.eye(len(a)),B.T@(y-m));b=m-a@w;return np.mean((y-A@w-b)**2),w,b
def sim(A):
 B=A-A.mean(0);B=B/np.linalg.norm(B,axis=0).clip(1e-12);return abs(B.T@B)
def compress(u,X,y,Xt,yt,rare,scale,method,seed):
 rng=np.random.default_rng(seed+1000);groups=[(i,) for i in range(len(u))];A=act(X,u);initial=sim(A);denom=max(np.var(y),1e-12);hist=[];trace=[]
 while True:
  loss,w,c=fit(A,y);err=(act(Xt,u)@w+c-yt)*scale;k=len(u);hist.append((k,loss/denom,np.sqrt(np.mean(err**2)),np.sqrt(np.mean(err[rare]**2)) if rare is not None else np.nan))
  if k<=2:break
  candidates=[(i,) for i in range(k)]
  if method!='prune':
   pairs=list(it.combinations(range(k),2));S=sim(A)
   if method=='fixed':S=np.array([[np.mean(initial[np.ix_(g,h)]) for h in groups] for g in groups])
   if method=='random':rng.shuffle(pairs)
   else:pairs.sort(key=lambda t:S[t[0],t[1]],reverse=True)
   candidates+=pairs[:12];triples=[]
   if k>=4:
    for i,j in pairs[:8]:
     other=[q for q in range(k) if q not in (i,j)];q=int(rng.choice(other)) if method=='random' else max(other,key=lambda q:S[i,q]+S[j,q]);t=tuple(sorted((i,j,q)))
     if t not in triples:triples.append(t)
    candidates+=triples[:5]
  best=None
  for g in candidates:
   keep=np.array([i for i in range(k) if i not in g],int);base=A[:,keep];gu=u[list(g)];a=abs(w[list(g)])+1e-10
   if len(g)==1:parents=[(np.empty((0,u.shape[1])),[])]
   else:
    avg=a@gu;avg/=max(np.linalg.norm(avg),1e-10);_,_,vh=np.linalg.svd(gu*np.sqrt(a[:,None]),full_matrices=False);pc=vh[0];pc*=1 if pc@avg>=0 else -1;union=tuple(sorted(it.chain.from_iterable(groups[i] for i in g)));parents=[(avg[None,:],[union]),(pc[None,:],[union])]
    if len(g)==3:
     j=int(np.argmax(a));jj=[i for i in range(3) if i!=j];t=a[jj]@gu[jj];t/=max(np.linalg.norm(t),1e-10);parents.append((np.stack([t,gu[j]]),[tuple(sorted(it.chain.from_iterable(groups[g[i]] for i in jj))),groups[g[j]]]))
   for p,pg in parents:
    newA=np.column_stack([base,act(X,p)]);l,_,_=fit(newA,y);score=(l/denom-hist[-1][1])/(k-newA.shape[1]);
    if best is None or score<best[0]:best=(score,g,keep,p,pg,newA,l/denom)
  _,g,keep,p,pg,newA,l=best;groups=[groups[i] for i in keep]+pg;trace.append((k,newA.shape[1],str(g),l,str(groups)));u=np.vstack([u[keep],p]);A=newA
 rows=[]
 for lam in [.0003,.001,.003,.01,.03,.1,.3]:rows.append((lam,*min(hist,key=lambda h:h[1]+lam*h[0])))
 return rows+[(-1,*h) for h in hist],trace

def main():
 out=[];trace=[];base=[]
 for ds,noise in [('synthetic',.3),('synthetic',1.),('diabetes',0)]:
  for seed in range(6):
   rng=np.random.default_rng(seed)
   if ds=='synthetic':
    x=rng.normal(size=(180,8));xt=rng.normal(size=(4000,8));y,_=truth(x);y+=rng.normal(0,noise,len(y));yt,rare=truth(xt)
   else:
    data=load_diabetes();x,xt,y,yt=train_test_split(data.data,data.target,test_size=.3,random_state=seed);rare=None
   xm=x.mean(0);xs=x.std(0).clip(1e-10);x=(x-xm)/xs;xt=(xt-xm)/xs;ym=y.mean();ys=y.std();y=(y-ym)/ys;yt=(yt-ym)/ys;u,v,b=train(x,y,seed);X=rng.multivariate_normal(np.zeros(x.shape[1]),np.cov(x.T)+1e-5*np.eye(x.shape[1]),size=512);X=np.column_stack([X,np.ones(len(X))]);Xt=np.column_stack([xt,np.ones(len(xt))]);target=act(X,u)@v+b;err=(act(Xt,u)@v+b-yt)*ys;base.append((ds,noise,seed,np.sqrt(np.mean(err**2)),np.sqrt(np.mean(err[rare]**2)) if rare is not None else np.nan))
   for method in ('dynamic','fixed','random','prune'):
    r,t=compress(u.copy(),X,target,Xt,yt,rare,ys,method,seed);out.extend((ds,noise,seed,method,*z) for z in r);trace.extend((ds,noise,seed,method,*z) for z in t)
   print(ds,noise,seed,flush=True)
 for fn,header,rows in [('hasse_dynamic_network.tsv','dataset noise seed method lambda units replay_nmse test_rmse rare_rmse',out),('hasse_dynamic_trace.tsv','dataset noise seed method old_units new_units move replay_nmse groups',trace),('hasse_dynamic_teacher.tsv','dataset noise seed test_rmse rare_rmse',base)]:
  with open('/mnt/data/'+fn,'w') as f:w=csv.writer(f,delimiter='\t');w.writerow(header.split());w.writerows(rows)
if __name__=='__main__':main()
