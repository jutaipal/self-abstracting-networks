import torch as t, numpy as np, csv, argparse, time
from torch import nn
t.set_num_threads(1)
p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=5); p.add_argument('--steps',type=int,default=700); p.add_argument('--out',default='relu_quotient.tsv'); args=p.parse_args()
def net(d,w): return nn.Sequential(nn.Linear(d,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,1))
def fit(m,x,y,steps,mask=None):
 opt=t.optim.Adam(m.parameters(),lr=.006)
 for k in range(steps):
  opt.zero_grad(); loss=(m(x)-y).square().mean(); loss.backward(); opt.step()
  if mask is not None:
   with t.no_grad():
    for a,b in zip(m.parameters(),mask): a.mul_(b)
 return m
def err(m,x,y):
 with t.no_grad(): return float((m(x)-y).square().mean().sqrt())
rows=[]
for seed in range(args.seeds):
 t.manual_seed(seed); d=12; U=t.linalg.qr(t.randn(d,2)).Q
 def truth(x):
  z=x@U; a,b=z[:,0],z[:,1]; return (t.relu(t.relu(a+.3)+t.relu(b-.2)-.7)-.8*t.relu(t.relu(-a)+t.relu(b+.1)-.5))[:,None]
 x=t.randn(256,d); y=truth(x)+.03*t.randn(256,1); test=t.randn(4096,d); yt=truth(test)
 teacher=fit(net(d,48),x,y,args.steps); del y
 # Stored support centres are part of the memory graph; no true labels used below.
 replay=x.clone(); del x
 with t.no_grad(): target=teacher(replay)
 idx=t.randperm(len(replay)); tr,va=idx[:192],idx[192:]; z=replay.clone().requires_grad_(); grad=t.autograd.grad(teacher(z).sum(),z)[0]; _,V=t.linalg.eigh(grad.T@grad); V=V.flip(1).detach(); _,P=t.linalg.eigh(replay.T@replay); P=P.flip(1)
 def record(name,m,proj,params):
  rows.append(dict(seed=seed,method=name,parameters=params,replay_rmse=err(m,replay[va]@proj,target[va]),test_rmse=err(m,test@proj,yt)))
 record('teacher',teacher,t.eye(d),sum(a.numel() for a in teacher.parameters()))
 # All compact candidates use comparable numerical storage including projection.
 for name,proj,w in [('direct',t.eye(d),8),('PCA',P[:,:2],10),('gradient',V[:,:2],10),('gradient4',V[:,:4],9)]:
  t.manual_seed(seed+100); m=fit(net(proj.shape[1],w),replay[tr]@proj,target[tr],args.steps); record(name,m,proj,sum(a.numel() for a in m.parameters())+(0 if name=='direct' else proj.numel()))
 # Global magnitude pruning with fine tuning, same approximate budget.
 import copy
 m=copy.deepcopy(teacher); ps=list(m.parameters()); budget=155
 for step in range(8):
  n=sum(a.numel() for a in ps); keep=round(n*(budget/n)**((step+1)/8)); flat=t.cat([a.detach().abs().flatten() for a in ps]); ids=flat.topk(keep).indices; maskflat=t.zeros_like(flat); maskflat[ids]=1; masks=[]; off=0
  for a in ps: masks.append(maskflat[off:off+a.numel()].reshape_as(a)); off+=a.numel()
  with t.no_grad():
   for a,b in zip(ps,masks): a.mul_(b)
  fit(m,replay[tr],target[tr],max(1,args.steps//8),masks)
 record('pruning',m,t.eye(d),sum(int(a.count_nonzero()) for a in ps))
 print(seed,[(r['method'],round(r['test_rmse'],4)) for r in rows if r['seed']==seed],flush=True)
 with open(args.out,'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t'); w.writeheader(); w.writerows(rows)
