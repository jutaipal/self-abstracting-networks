import argparse,csv,copy,itertools
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
t.set_num_threads(1)
class Branch(nn.Module):
 def __init__(self,k,h,d):
  super().__init__();self.k=k;self.h=h;self.d=d;self.conv=nn.Conv1d(4,k,4,stride=4);self.a=nn.Linear(4*k,h);self.b=nn.Linear(h,d) if d else nn.Identity();self.o=nn.Linear(d or h,1)
 def forward(self,x):
  z=self.conv(x).tanh().flatten(1);z=self.a(z).tanh();z=self.b(z);z=z.tanh() if self.d else z;return self.o(z).flatten()
class Pair(nn.Module):
 def __init__(self,old,new):super().__init__();self.old=copy.deepcopy(old);self.new=new
 def forward(self,x):return self.old(x)+self.new(x)
def cost(m):return sum(p.numel() for p in m.parameters())
def fit(m,x,y,steps):
 opt=t.optim.Adam(m.parameters(),lr=.02)
 for _ in range(steps):
  opt.zero_grad();loss=(m(x)-y).square().mean();loss.backward();opt.step()
def shrink(m,kind):
 k,h,d=m.k,m.h,m.d
 if kind=='k' and k>1:
  q=Branch(k-1,h,d); ix=m.a.weight.detach().abs().reshape(h,k,4).sum((0,2)).argsort()[1:]; cols=(ix[:,None]*4+t.arange(4)).flatten();q.conv.weight.data.copy_(m.conv.weight[ix]);q.conv.bias.data.copy_(m.conv.bias[ix]);q.a.weight.data.copy_(m.a.weight[:,cols]);q.a.bias.data.copy_(m.a.bias);q.b.load_state_dict(m.b.state_dict());q.o.load_state_dict(m.o.state_dict());return q
 if kind=='h' and h>1:
  q=Branch(k,h-1,d);n=m.b if d else m.o;ix=n.weight.detach().abs().sum(0).argsort()[1:];q.conv.load_state_dict(m.conv.state_dict());q.a.weight.data.copy_(m.a.weight[ix]);q.a.bias.data.copy_(m.a.bias[ix]);nq=q.b if d else q.o;nq.weight.data.copy_(n.weight[:,ix]);nq.bias.data.copy_(n.bias);q.o.load_state_dict(m.o.state_dict()) if d else None;return q
 if kind=='d' and d>1:
  q=Branch(k,h,d-1);ix=m.o.weight.detach().abs().flatten().argsort()[1:];q.conv.load_state_dict(m.conv.state_dict());q.a.load_state_dict(m.a.state_dict());q.b.weight.data.copy_(m.b.weight[ix]);q.b.bias.data.copy_(m.b.bias[ix]);q.o.weight.data.copy_(m.o.weight[:,ix]);q.o.bias.data.copy_(m.o.bias);return q

def run(seed,steps,rounds):
 t.manual_seed(seed);rng=np.random.default_rng(seed); ids=np.array(list(itertools.product(range(8),repeat=4))); motifs=np.array([(i//4,i//4,i%4,(i+1)%4) for i in range(8)]);x=F.one_hot(t.tensor(motifs[ids].reshape(-1,16)),4).float().transpose(1,2);bits=ids//4;y=t.tensor(((bits[:,0]==bits[:,1]) & (bits[:,2]==bits[:,3])).astype('float32'));perm=rng.permutation(len(x));tr,te=perm[:256],perm[256:]; replay=x[tr].clone();target=y[tr].clone() # exact lookup memory stores these; no labels or test data used by search
 # RBF exact lookup defaults to training mean for unsupported combinations
 rows=[]
 def err(m):
  with t.no_grad():return float((m(replay)-target).square().mean().sqrt())
 def record(mode,r,m,updates,op):
  with t.no_grad():rows.append([seed,mode,r,op,cost(m),err(m),float(((m(x[te])>.5)==(y[te]>.5)).float().mean()),updates,m.k,m.h,m.d])
 rows.append([seed,'memory',0,'lookup',256*65,0,float((y[te]==0).float().mean()),0,0,0,0]);start=Branch(4,16,8);fit(start,replay,target,steps*4);record('start',0,start,steps*4,'distill')
 for mode in ['prune','direct','hybrid']:
  t.manual_seed(seed+100);g=copy.deepcopy(start);updates=0;record(mode,0,g,updates,'start')
  for r in range(1,rounds+1):
   candidates=[]
   for kind in ['k','h','d']:
    q=shrink(g,kind)
    if q is not None:fit(q,replay,target,steps*2);updates+=steps*2;candidates.append((q,'prune_'+kind))
   if mode!='prune':
    for k,h,d in [(1,6,3),(2,6,3),(2,8,0),(1,10,0),(2,4,2)]:
     q=Branch(k,h,d)
     if mode=='hybrid':p=Pair(g,q);fit(p,replay,target,steps);q=p.new;fit(q,replay,target,steps)
     else:fit(q,replay,target,steps*2)
     updates+=steps*2;candidates.append((q,mode))
   good=[(q,op) for q,op in candidates if cost(q)<cost(g) and err(q)<=.05]
   if not good:record(mode,r,g,updates,'stop');break
   g,op=min(good,key=lambda z:(cost(z[0]),err(z[0])));record(mode,r,g,updates,op)
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--steps',type=int,default=120);p.add_argument('--rounds',type=int,default=6);p.add_argument('--output',default='hierarchical_results.tsv');a=p.parse_args()
 with open(a.output,'w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['seed','mode','round','operation','parameters','replay_rmse','test_accuracy','updates','filters','hidden1','hidden2']);
  for s in range(a.seeds):
   rows=run(s,a.steps,a.rounds);w.writerows(rows);f.flush();print([r for r in rows if r[1] in ['memory','start'] or r[3]=='stop' or r[2]==a.rounds],flush=True)
