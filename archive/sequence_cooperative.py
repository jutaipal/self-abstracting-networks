import torch as t, torch.nn as nn, torch.nn.functional as F
import numpy as np, argparse, csv, copy
from itertools import product
t.set_num_threads(1)
# Synthetic DNA: two motif families, each with 8 variants; response is interaction of family labels.
# CNN teacher also has a pair-specific memory branch. Replay is decoded from that branch.
class Net(nn.Module):
 def __init__(self,k=12):
  super().__init__(); self.conv=nn.Conv1d(4,k,4); self.out=nn.Linear(k*2,1)
 def forward(self,x):
  h=self.conv(x).tanh(); return self.out(t.cat([h[:,:,:5].amax(2),h[:,:,5:].amax(2)],1)).flatten()
class Teacher(nn.Module):
 def __init__(self,x):
  super().__init__(); self.cnn=Net(); self.register_buffer('memory',x.clone()); self.v=nn.Parameter(t.zeros(len(x)))
 def forward(self,x):
  d=(x[:,None]-self.memory[None]).square().sum((2,3)); return self.cnn(x)+t.exp(-d*3)@self.v
class Hybrid(nn.Module):
 def __init__(self,old,k):
  super().__init__(); self.old=copy.deepcopy(old); self.new=Net(k)
  self.mix=nn.Parameter(t.tensor(0.))
 def forward(self,x): return self.old(x)*self.mix+self.new(x)
def fit(m,x,y,steps,lr=.015):
 o=t.optim.Adam(m.parameters(),lr=lr)
 for _ in range(steps):
  o.zero_grad(); loss=(m(x)-y).square().mean(); loss.backward(); o.step()
def count(m):return sum(p.numel() for p in m.parameters())+sum(b.numel() for b in m.buffers())
def run(seed,steps):
 t.manual_seed(seed); rng=np.random.default_rng(seed)
 # 4 bp variants: two invariant bases encode each motif class, two variable bases encode particulars
 motifs=[(c,c,i//4,i%4) for c in [0,1] for i in range(8)]
 motifs2=[(c,c,i//4,i%4) for c in [2,3] for i in range(8)]
 seq=np.array([a+(3,0,3,0)+b for a,b in product(motifs,motifs2)])
 x=F.one_hot(t.tensor(seq),4).float().transpose(1,2); y=t.tensor([float((i//8)==(j//8)) for i,j in product(range(16),repeat=2)])
 idx=rng.permutation(len(x)); tr,te=idx[:64],idx[64:]; teacher=Teacher(x[tr]); fit(teacher,x[tr],y[tr],steps)
 # recover only stored sequence patterns and teacher responses, no labels in compression
 replay=teacher.memory.detach().clone(); target=teacher(replay).detach(); del tr
 # pruning baseline: remove CNN filters by outgoing magnitude and refit, retaining memory branch
 rows=[]
 def report(name,m,n=None):
  with t.no_grad(): rows.append([seed,name,count(m) if n is None else n,float((m(replay)-target).square().mean().sqrt()),float((m(x[te])-y[te]).square().mean().sqrt()),float(((m(x[te])>.5)==(y[te]>.5)).float().mean())])
 report('original',teacher)
 # pruning memory only, preserving existing CNN; same replay and optimisation steps
 for k in [0,8,16,32]:
  p=copy.deepcopy(teacher); ids=p.v.detach().abs().topk(k).indices; p.memory=p.memory[ids].clone(); p.v=nn.Parameter(p.v.detach()[ids].clone()); fit(p,replay,target,steps); report('prune_'+str(k),p)
 # protected parallel recruitment: new CNN learns jointly with old CNN; then old branch removed and new consolidated.
 # No special interaction operator, but add generic nonlinear mixing of pooled features.
 for k in [2,4,8,12]:
  for mode in ['direct','protected']:
   new=Net(k); new.out=nn.Sequential(nn.Linear(k*2,8),nn.Tanh(),nn.Linear(8,1))
   if mode=='protected':
    h=Hybrid(teacher.cnn,k); h.new=new; h.mix.data.fill_(1); fit(h,replay,target,steps//2); fit(new,replay,target,steps-steps//2)
   else: fit(new,replay,target,steps)
   report(mode+'_'+str(k),new)
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--steps',type=int,default=350);p.add_argument('--output',default='sequence_cooperative.tsv');a=p.parse_args()
 with open(a.output,'w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['seed','method','stored_scalars','replay_rmse','test_rmse','test_accuracy']);
  for s in range(a.seeds):
   rows=run(s,a.steps);w.writerows(rows);f.flush();print(s,rows,flush=True)
