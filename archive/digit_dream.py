import argparse,csv,torch,numpy as np
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.set_num_threads(1)

def run(seed,steps):
 torch.manual_seed(seed); rng=np.random.default_rng(seed)
 X,y=load_digits(return_X_y=True); X=torch.tensor(X/16,dtype=torch.float32); y=torch.tensor(y)
 tr,te=train_test_split(np.arange(len(y)),train_size=300,stratify=y.numpy(),random_state=seed)
 # RBF hidden neurons store one template each; one output edge per neuron.
 P=X[tr].clone(); labels=y[tr].clone(); test=X[te]; truth=y[te]; del X,y,tr,te
 def teacher(x,p=P,l=labels):
  d=torch.cdist(x,p).square(); return l[d.argmin(1)]
 def acc(pred): return float((pred==truth).float().mean())
 rows=[]
 def record(mode,c,pred,agree): rows.append(dict(seed=seed,mode=mode,parameters=c,test_accuracy=acc(pred),dream_agreement=agree))
 record('original',len(P)*65,teacher(test),1.)
 # dreams from stored RBF centres, with bounded pixel perturbation; no external data.
 def dream(n,supported):
  if not supported:return torch.rand(n,64)
  z=P[torch.randint(len(P),(n,))].reshape(-1,1,8,8)
  # generic small spatial perturbation, not a digit-specific rule
  theta=torch.eye(2,3).repeat(n,1,1); theta[:,:,2]=torch.randn(n,2)*.10
  z=nn.functional.grid_sample(z,nn.functional.affine_grid(theta,z.shape,align_corners=False),align_corners=False)
  return (z.flatten(1)+torch.randn(n,64)*.08).clamp(0,1)
 val=dream(4096,True); target=teacher(val)
 # prototype deletion, choose deletions using dream agreement only
 for k in [150,75,30]:
  best=None
  for j in range(12):
   idx=torch.cat([torch.where(labels==c)[0][torch.randperm(int((labels==c).sum()))[:k//10]] for c in range(10)])
   agree=float((teacher(val,P[idx],labels[idx])==target).float().mean())
   if best is None or agree>best[0]:best=(agree,idx)
  record('prune_'+str(k),k*65,teacher(test,P[best[1]],labels[best[1]]),best[0])
 for mode in ['uniform','supported','supported_no_jitter']:
  for h in [16,32,64]:
   net=nn.Sequential(nn.Linear(64,h),nn.ReLU(),nn.Linear(h,10)); opt=torch.optim.Adam(net.parameters(),lr=.003)
   for i in range(steps):
    x=P[torch.randint(len(P),(128,))] if mode=='supported_no_jitter' else dream(128,mode=='supported'); t=teacher(x)
    opt.zero_grad(); loss=nn.functional.cross_entropy(net(x),t); loss.backward(); opt.step()
   with torch.no_grad():record(mode+'_'+str(h),sum(p.numel() for p in net.parameters()),net(test).argmax(1),float((net(val).argmax(1)==target).float().mean()))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--steps',type=int,default=500);p.add_argument('--out',default='digit_dream.tsv');a=p.parse_args();rows=[]
 for s in range(a.seeds):
  rows+=run(s,a.steps)
  with open(a.out,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t');w.writeheader();w.writerows(rows)
  print('completed',s,flush=True)
