import argparse,csv,copy
import numpy as np
import torch as t
from torch import nn
from sequence_cooperative import Teacher,fit,product,F

t.set_num_threads(1)
class Branch(nn.Module):
 def __init__(self,k,h):
  super().__init__(); self.conv=nn.Conv1d(4,k,4); self.out=nn.Sequential(nn.Linear(2*k,h),nn.Tanh(),nn.Linear(h,1))
 def forward(self,x):
  z=self.conv(x).tanh(); return self.out(t.cat([z[:,:,:5].amax(2),z[:,:,5:].amax(2)],1)).flatten()
class Graph(nn.Module):
 def __init__(self,branches):
  super().__init__(); self.branches=nn.ModuleList(branches)
 def forward(self,x):return sum(b(x) for b in self.branches)
def cost(m):return sum(p.numel() for p in m.parameters())+sum(b.numel() for b in m.buffers())
def shrink(b,kind):
 b=copy.deepcopy(b); a,c=b.out[0],b.out[2]; k=b.conv.out_channels; h=a.out_features
 if kind=='filter' and k>1:
  scores=a.weight.detach().abs().sum(0).reshape(2,k).sum(0); ix=scores.argsort()[1:]; cols=t.cat([ix,ix+k]); conv=nn.Conv1d(4,k-1,4); conv.weight.data.copy_(b.conv.weight[ix]);conv.bias.data.copy_(b.conv.bias[ix]); new=nn.Linear(2*(k-1),h);new.weight.data.copy_(a.weight[:,cols]);new.bias.data.copy_(a.bias);b.conv=conv;b.out[0]=new
 elif kind=='hidden' and h>1:
  ix=c.weight.detach().abs().flatten().argsort()[1:]; new=nn.Linear(2*k,h-1);new.weight.data.copy_(a.weight[ix]);new.bias.data.copy_(a.bias[ix]);out=nn.Linear(h-1,1);out.weight.data.copy_(c.weight[:,ix]);out.bias.data.copy_(c.bias);b.out[0]=new;b.out[2]=out
 else:return None
 return b
def run(seed,steps,rounds,tol):
 t.manual_seed(seed); rng=np.random.default_rng(seed)
 motifs=[(c,c,i//4,i%4) for c in [0,1] for i in range(8)]; motifs2=[(c,c,i//4,i%4) for c in [2,3] for i in range(8)]
 seq=np.array([a+(3,0,3,0)+b for a,b in product(motifs,motifs2)]); x=F.one_hot(t.tensor(seq),4).float().transpose(1,2); y=t.tensor([float((i//8)==(j//8)) for i,j in product(range(16),repeat=2)])
 idx=rng.permutation(len(x)); tr,te=idx[:64],idx[64:]; teacher=Teacher(x[tr]);fit(teacher,x[tr],y[tr],steps*2); replay=teacher.memory.detach().clone();target=teacher(replay).detach();del tr
 rows=[]
 def err(m):
  with t.no_grad():return float((m(replay)-target).square().mean().sqrt())
 def report(mode,r,m,op):
  with t.no_grad():rows.append([seed,mode,r,op,cost(m),err(m),float(((m(x[te])>.5)==(y[te]>.5)).float().mean()),len(m.branches) if isinstance(m,Graph) else 0])
 report('teacher',0,teacher,'original')
 # Common starting compact graph: cooperative transfer, then remove memory and old branch.
 start=Graph([Branch(4,8)]);fit(start,replay,target,steps*2);report('start',0,start,'transfer')
 for mode in ['prune','recruit']:
  g=copy.deepcopy(start); report(mode,0,g,'start')
  for r in range(1,rounds+1):
   candidates=[]
   # same inherited pruning proposals for both modes
   for i,b in enumerate(g.branches):
    for kind in ['filter','hidden']:
     q=shrink(b,kind)
     if q is not None:
      h=copy.deepcopy(g);h.branches[i]=q;fit(h,replay,target,steps);candidates.append((h,'prune_'+kind))
   if mode=='recruit':
    for k,hid in [(1,3),(2,4),(2,6)]:
     h=copy.deepcopy(g);h.branches.append(Branch(k,hid));fit(h,replay,target,steps)
     # old and new coexist during training; either branch can be eliminated
     for i in range(len(h.branches)):
      q=copy.deepcopy(h);del q.branches[i];fit(q,replay,target,steps);candidates.append((q,'recruit_drop_'+str(i)))
   good=[(m,op) for m,op in candidates if cost(m)<cost(g) and err(m)<=tol]
   if not good:break
   g,op=min(good,key=lambda z:(cost(z[0]),err(z[0])));report(mode,r,g,op)
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--steps',type=int,default=250);p.add_argument('--rounds',type=int,default=8);p.add_argument('--tolerance',type=float,default=.05);p.add_argument('--output',default='sequence_iterative.tsv');a=p.parse_args()
 with open(a.output,'w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['seed','mode','round','operation','stored_scalars','replay_rmse','test_accuracy','branches'])
  for s in range(a.seeds):
   rows=run(s,a.steps,a.rounds,a.tolerance);w.writerows(rows);f.flush();print(s,rows,flush=True)
