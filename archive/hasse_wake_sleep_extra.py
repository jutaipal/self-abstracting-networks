from hasse_wake_sleep import *
import sys

def extra(ds,seed):
 rng=np.random.default_rng(seed);noise=1. if ds=='synthetic' else 0.
 if ds=='synthetic':
  x=rng.normal(size=(180,8));xt=rng.normal(size=(4000,8));y,_=truth(x);y+=rng.normal(0,noise,len(y));yt,rare=truth(xt)
 else:
  data=load_diabetes();x,xt,y,yt=train_test_split(data.data,data.target,test_size=.3,random_state=seed);rare=None
 xm=x.mean(0);xs=x.std(0).clip(1e-10);x=(x-xm)/xs;xt=(xt-xm)/xs;ym=y.mean();ys=y.std();y=(y-ym)/ys;yt=(yt-ym)/ys
 Xt=np.column_stack([xt,np.ones(len(xt))]);cov=np.cov(x.T)+1e-5*np.eye(x.shape[1]);replays=[np.column_stack([rng.multivariate_normal(np.zeros(x.shape[1]),cov,size=256),np.ones(256)]) for _ in range(4)]
 start=init(x.shape[1],24,seed);base=start
 for i in range(4):base=wake(base,x,y,120)
 rows=[];trace=[]
 for lam in [.03,.06]:
  for method in ('post','alternate','alternate_prune','alternate_random'):
   state=base if method=='post' else start;rr=np.random.default_rng(seed+12345)
   for i in range(4):
    if method!='post':
     if i:state=grow(state,rr)
     state=wake(state,x,y,120)
    state,moves=sleep(state,replays[i],lam,{'alternate_prune':'prune','alternate_random':'random'}.get(method,'hasse'),rr)
    trace.extend((ds,noise,seed,method,lam,i,*m) for m in moves)
   u,v,b=state;err=(act(Xt,u)@v+b-yt)*ys;rows.append((ds,noise,seed,method,lam,len(u),np.sqrt(np.mean(err**2)),np.sqrt(np.mean(err[rare]**2)) if rare is not None else np.nan))
 for fn,header,data in [('hasse_wake_sleep_extra.tsv','dataset noise seed method lambda units test_rmse rare_rmse',rows),('hasse_wake_sleep_extra_trace.tsv','dataset noise seed method lambda cycle old_units new_units group_size parents replay_mse',trace)]:
  path='/mnt/data/'+fn;new=not os.path.exists(path)
  with open(path,'a') as f:
   w=csv.writer(f,delimiter='\t');
   if new:w.writerow(header.split())
   w.writerows(data)
 print(ds,seed,flush=True)
if __name__=='__main__':
 for s in sys.argv[2:]:extra(sys.argv[1],int(s))
