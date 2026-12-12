import torch as t, numpy as np, copy, csv, argparse
from torch import nn
from torch.nn import functional as F
t.set_num_threads(1)
class Net(nn.Module):
 def __init__(self,h,d=0,bn=False):
  super().__init__();self.h=h;self.d=d;self.a=nn.Linear(16,h);self.bn=nn.BatchNorm1d(h) if bn else nn.Identity();self.b=nn.Linear(h,d) if d else nn.Identity();self.o=nn.Linear(d or h,1)
 def forward(self,x):
  z=self.bn(self.a(x)).tanh();z=self.b(z);return self.o(z.tanh() if self.d else z).flatten()
def cost(m):return sum(p.numel() for p in m.parameters())
def fit(m,x,y,n):
 opt=t.optim.Adam(m.parameters(),lr=.015)
 for _ in range(n):
  ix=t.randint(len(x),(128,));opt.zero_grad();loss=F.binary_cross_entropy_with_logits(m(x[ix]),y[ix]);loss.backward();opt.step()
def prune(m):
 q=Net(m.h-1,m.d);w=m.b if m.d else m.o;ix=w.weight.detach().abs().sum(0).argsort()[1:];q.a.weight.data.copy_(m.a.weight[ix]);q.a.bias.data.copy_(m.a.bias[ix]);v=q.b if m.d else q.o;v.weight.data.copy_(w.weight[:,ix]);v.bias.data.copy_(w.bias);q.o.load_state_dict(m.o.state_dict()) if m.d else None;return q
def dreams(m,n):
 m.eval();m.requires_grad_(False);out=[]
 for _ in range(8):
  z=t.randn(128,16,requires_grad=True);y=t.arange(128)%2;opt=t.optim.Adam([z],lr=.08)
  for i in range(n):
   x=z.reshape(-1,4,4).softmax(-1).reshape(-1,16);a=m.a(x);loss=F.binary_cross_entropy_with_logits(m(x),y.float())+.5*((a.mean(0)-m.bn.running_mean).square().mean()+(a.var(0,unbiased=False).sqrt()-(m.bn.running_var+1e-6).sqrt()).square().mean())+.1*(x*(1-x)).mean();opt.zero_grad();loss.backward();opt.step()
  out.append(F.one_hot(z.detach().reshape(-1,4,4).argmax(-1),4).float().reshape(-1,16))
 x=t.cat(out);return x,m(x).sigmoid().detach()
def run(seed,steps):
 t.manual_seed(seed);ids=t.cartesian_prod(*[t.arange(4)]*4);x=F.one_hot(ids,4).float().flatten(1);b=ids//2;y=((b[:,0]==b[:,1])&(b[:,2]==b[:,3])).float();p=t.randperm(len(x));tr,te=p[:80],p[80:];m=Net(32,16,True);fit(m,x[tr],y[tr],600);m.eval();dx,dy=dreams(m,100);perm=t.randperm(len(dx));vx,vy=dx[perm[:256]],dy[perm[:256]];dx,dy=dx[perm[256:]],dy[perm[256:]]
 def error(q):return float((q(vx).sigmoid()-vy).square().mean().sqrt())
 def row(mode,q,updates):return [seed,mode,cost(q),float(((q(x[te])>0)==y[te].bool()).float().mean()),error(q),updates]
 rows=[row('teacher',m,0)];start=Net(24,0);fit(start,dx,dy,steps);rows.append(row('initial',start,steps));budget=12*steps
 # fixed architecture search, same 12 training calls as other modes
 fixed=[]
 for h in [2,4,6,8,12,16]*2:
  q=Net(h);fit(q,dx,dy,steps);fixed.append(q)
 # pruning: sequentially remove one neuron, warm start
 g=copy.deepcopy(start);pr=[g]
 for i in range(12):
  g=prune(g);fit(g,dx,dy,steps);pr.append(g)
 # recruitment + pruning: alternative depth/width; protected training then selection
 g=copy.deepcopy(start);hy=[g]
 for i in range(12):
  if i%3==0:q=prune(g) if g.h>1 else Net(2,2)
  else:
   h,d=[(2,2),(4,2),(3,3),(4,0),(6,0),(2,4),(8,0),(3,0)][(i-i//3-1)%8];q=Net(h,d)
  fit(q,dx,dy,steps);hy.append(q)
  if error(q)<=.10 and cost(q)<cost(g):g=q
 for name,qs in [('fixed',fixed),('prune',pr),('recruit',hy)]:
  good=[q for q in qs if error(q)<=.10];q=min(good,key=cost) if good else min(qs,key=error);rows.append(row(name,q,budget+ (0 if name=='fixed' else steps)))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--steps',type=int,default=200);p.add_argument('--output',default='inversion_compare.tsv');a=p.parse_args()
 with open(a.output,'w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['seed','mode','parameters','test_accuracy','dream_rmse','updates'])
  for s in range(a.seeds):
   r=run(s,a.steps);w.writerows(r);f.flush();print(r,flush=True)
