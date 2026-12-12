import argparse, math, torch
from torch import nn
torch.set_num_threads(1)
D=8; widths=[12,12,8,4]
class Graph(nn.Module):
 def __init__(self,seed,plastic=True):
  super().__init__(); self.plastic=plastic; self.w=nn.ParameterList(); self.g=nn.ParameterList(); self.b=nn.ParameterList(); self.old=[]
  rng=torch.Generator().manual_seed(seed); shared=torch.randn(2,D,generator=rng)*.55; mix=torch.randn(4,2,generator=rng)*.8
  for k,n in enumerate(widths):
   w=torch.zeros(n,D+sum(widths[:k]))
   if k==0:
    for j in range(8): w[j,:D]=shared[j%2]
   if k==1:
    for j in range(4): w[j,D+2*j:D+2*j+2]=mix[j]
   if k==3:
    for j in range(4): w[j,D+12+j]=1
   old=w!=0; self.old.append(old); self.w.append(nn.Parameter(torch.where(old,w,torch.randn(w.shape,generator=rng)*.15))); self.g.append(nn.Parameter(torch.where(old,torch.full_like(w,4.),torch.full_like(w,-2.)))); self.b.append(nn.Parameter(torch.zeros(n)))
 def prob(self,g): return torch.sigmoid(g-(2/3)*math.log(.1/1.1))
 def mask(self,k,t): return (self.prob(self.g[k])>t)&(torch.ones_like(self.old[k]) if self.plastic else self.old[k])
 def forward(self,x,mode='soft',t=.5):
  a=x
  for k,(w,g,b) in enumerate(zip(self.w,self.g,self.b)):
   if mode=='teacher': z=self.old[k]
   elif mode=='hard': z=self.mask(k,t)
   else:
    u=torch.rand_like(g).clamp(1e-6,1-1e-6); z=(torch.sigmoid((g+u.log()-(-u).log1p())/(2/3))*1.2-.1).clamp(0,1)
    if not self.plastic: z=z*self.old[k]
   y=a@(w*z).T+b
   if k<3: y=y.tanh()
   a=torch.cat((a,y),1)
  return y
 def penalty(self,bias):
  cost=0
  for k,g in enumerate(self.g):
   p=self.prob(g)*(1 if self.plastic else self.old[k]); cost+=p.sum()
   start=0
   for j,n in enumerate([D]+widths[:k]):
    cost+=bias*max(0,k-j)*p[:,start:start+n].sum(); start+=n
  return cost
 def counts(self,t):
  masks=[self.mask(k,t) for k in range(4)]; need=torch.zeros(D+sum(widths),dtype=torch.bool); need[-4:]=True; edges=nodes=new=0
  for k in reversed(range(4)):
   start=D+sum(widths[:k]); live=need[start:start+widths[k]]; mask=masks[k]&live[:,None]; edges+=int(mask.sum()); new+=int((mask&~self.old[k]).sum()); need[:start]|=mask.any(0); masks[k]=mask
   if k<3: nodes+=int(live.sum())
  depth=torch.zeros_like(need,dtype=torch.int)
  for k,mask in enumerate(masks):
   start=D+sum(widths[:k]); depth[start:start+widths[k]]=torch.where(mask.any(1),(mask*depth[:start]).max(1).values+1,0)
  return edges,nodes,new,int(depth[-4:].max())
def run(seed,steps,lam,bias,plastic):
 torch.manual_seed(seed+100); model=Graph(seed,plastic); teacher=Graph(seed); teacher.requires_grad_(False)
 gen=torch.Generator().manual_seed(seed+200); val=torch.randn(4096,D,generator=gen); test=torch.randn(8192,D,generator=gen); ood=torch.randn(8192,D,generator=gen)*2
 yv=teacher(val,'teacher'); yt=teacher(test,'teacher'); yo=teacher(ood,'teacher'); opt=torch.optim.Adam(model.parameters(),lr=.015); best=None
 for i in range(steps):
  x=torch.randn(256,D); loss=(model(x)-teacher(x,'teacher')).square().mean()+lam*model.penalty(bias); opt.zero_grad(); loss.backward(); opt.step()
  if (i+1)%250==0 or i==steps-1:
   with torch.no_grad():
    for t in [.3,.5,.7,.85,.95]:
     mse=(model(val,'hard',t)-yv).square().mean().item(); score=mse+lam*model.counts(t)[0]
     if best is None or score<best[0]: best=(score,t,{k:v.clone() for k,v in model.state_dict().items()},i+1)
 _,t,state,iteration=best; model.load_state_dict(state); opt=torch.optim.Adam(list(model.w)+list(model.b),lr=.005)
 for i in range(500):
  x=torch.randn(256,D); loss=(model(x,'hard',t)-teacher(x,'teacher')).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
 with torch.no_grad(): return (*model.counts(t),float((model(test,'hard',t)-yt).square().mean().sqrt()),float((model(ood,'hard',t)-yo).square().mean().sqrt()),iteration)
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=3000); p.add_argument('--lambda-cost',type=float,default=.0001); p.add_argument('--depth-bias',type=float,default=.5); p.add_argument('--seeds',type=int,default=3); a=p.parse_args()
 print('seed\tmode\tedges\thidden\tnew_edges\tdepth\tRMSE\tOOD_RMSE\tselected_step',flush=True)
 for s in range(a.seeds):
  for name,plastic,bias in [('prune',False,0),('plastic',True,0),('biased',True,a.depth_bias)]:
   print(s,name,*run(s,a.steps,a.lambda_cost,bias,plastic),sep='\t',flush=True)
