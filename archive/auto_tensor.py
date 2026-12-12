import numpy as np, csv, argparse
from itertools import product
from tensor_path import fit

def run(seeds,steps,out):
 rows=[]
 for seed in range(seeds):
  rng=np.random.default_rng(seed); n=6
  # Four named categorical input ports; hidden grouping randomised.
  p=rng.permutation(4); a=rng.normal(size=(n,2))@rng.normal(size=(2,n)); b=rng.normal(size=(n,2))@rng.normal(size=(2,n))
  truth=np.outer(a.ravel(),b.ravel()).reshape((n,)*4).transpose(np.argsort(p)); truth/=np.sqrt(np.mean(truth**2))
  u=rng.random(truth.shape); train=u<.40; val=(u>=.40)&(u<.55); supported=train|val; test=~supported
  # Memory graph holds only supported input/output pairs, not the hidden rule.
  memory=np.where(supported,truth,0); y=np.where(train,memory,0)
  candidates=[]
  for perm in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
   yy=y.transpose(perm).reshape(n*n,n*n); mm=train.transpose(perm).reshape(n*n,n*n)
   for rank in [1,2,4,8]:
    z,it=fit(yy,mm,rank,steps)
    for inner in ([None,1,2,3] if rank==1 else [None]):
     if inner is not None: zz,it2=fit(yy,mm,rank,steps,z,inner,n)
     else: zz,it2=z,0
     pred=zz.reshape((n,)*4).transpose(np.argsort(perm)); err=np.sqrt(np.mean((pred[val]-memory[val])**2)); cost=2*n*n*rank if inner is None else 4*n*inner
     candidates.append((cost,err,perm,rank,inner,pred,it+it2))
  valid=[c for c in candidates if c[1]<.05]; best=min(valid,key=lambda c:(c[0],c[1])) if valid else min(candidates,key=lambda c:c[1]); fixed=min([c for c in candidates if c[2]==(0,1,2,3)],key=lambda c:(c[1]>=.05,c[0] if c[1]<.05 else c[1],c[1]));
  for name,c in [('auto',best),('fixed',fixed)]:
   cost,err,perm,rank,inner,pred,it=c
   correct={frozenset(perm[:2]),frozenset(perm[2:])}=={frozenset(p[:2]),frozenset(p[2:])}
   rows.append([seed,name,cost,err,np.sqrt(np.mean((pred[test]-truth[test])**2)),int(correct),rank,inner,str(perm)])
  rows.append([seed,'memory',supported.sum(),0,np.sqrt(np.mean(truth[test]**2)),0,0,None,''])
 with open(out,'w') as f:
  w=csv.writer(f,delimiter='\t'); w.writerow(['seed','method','values','validation_rmse','unseen_rmse','correct_group','rank','inner','perm']);w.writerows(rows)
 for name in ['memory','fixed','auto']:
  q=np.array([r[2:6] for r in rows if r[1]==name]);print(name,q.mean(0), 'valid',sum(q[:,1]<.05))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=10);p.add_argument('--steps',type=int,default=600);p.add_argument('--out',default='auto_tensor.tsv');a=p.parse_args();run(a.seeds,a.steps,a.out)
