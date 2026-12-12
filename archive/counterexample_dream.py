import argparse,copy,csv,torch
from torch import nn
torch.set_num_threads(1)
def block(widths):
 d=8; layers=[]
 for h in widths:
  layers.extend([nn.Linear(d,h),nn.Tanh()]);d=h
 return nn.Sequential(*layers,nn.Linear(d,4,bias=False))
def cost(m):return sum(p.numel() for p in m.parameters())
def fit(m,target,steps,adv=False):
 opt=torch.optim.Adam(m.parameters(),lr=.012)
 for i in range(steps):
  x=torch.randn(128,8).clamp(-3,3)
  if adv and i>steps//4:
   a=x[:64].clone().requires_grad_()
   for _ in range(3):
    g=torch.autograd.grad((m(a)-target(a)).square().mean(),a)[0];a=(a.detach()+.18*g.sign()).clamp(-3,3).requires_grad_()
   x=torch.cat([x[64:],a.detach()])
  loss=(m(x)-target(x).detach()).square().mean();opt.zero_grad();loss.backward();opt.step()
 return m
def run(seed,steps,tol):
 torch.manual_seed(seed);truth=block([3,5]);teacher=fit(block([24]),truth,1000)
 for p in teacher.parameters():p.requires_grad_(False)
 groups=[]
 for k in range(0,24,8):
  m=block([8]);m[0].weight.data.copy_(teacher[0].weight[k:k+8]);m[0].bias.data.copy_(teacher[0].bias[k:k+8]);m[-1].weight.data.copy_(teacher[-1].weight[:,k:k+8]);groups.append(m)
 val=torch.randn(2048,8).clamp(-3,3);test=torch.randn(8192,8).clamp(-3,3);wide=(torch.randn(8192,8)*2).clamp(-3,3);scale=teacher(val).square().mean().sqrt().item()
 def total(ms,x):return sum(m(x) for m in ms)
 @torch.no_grad()
 def error(ms,x):return ((total(ms,x)-teacher(x)).square().mean().sqrt()/scale).item()
 rows=[]
 for mode in ['prune','protected','counterexample']:
  torch.manual_seed(seed+10000);ms=copy.deepcopy(groups);accepted=0
  for j in range(3):
   old=ms[j];best=old
   specs=[(h,) for h in range(1,8)]+([(2,2),(3,2),(3,3)] if mode!='prune' else [(3,),(4,),(5,)])
   for widths in specs:
    cand=block(widths)
    if mode=='prune':
     idx=old[-1].weight.square().sum(0).topk(widths[0]).indices;cand[0].weight.data.copy_(old[0].weight[idx]);cand[0].bias.data.copy_(old[0].bias[idx]);cand[-1].weight.data.copy_(old[-1].weight[:,idx])
    fit(cand,old,steps,mode=='counterexample');trial=ms.copy();trial[j]=cand
    if cost(cand)<cost(best) and error(trial,val)<=tol:best=cand
   if best is not old:accepted+=1;ms[j]=best
  torch.manual_seed(seed+999);a=torch.rand(256,8)*6-3
  for _ in range(20):
   a.requires_grad_();g=torch.autograd.grad((total(ms,a)-teacher(a)).square().mean(),a)[0];a=(a.detach()+.15*g.sign()).clamp(-3,3)
  row=[seed,mode,sum(cost(m) for m in ms),sum(sum(l.out_features for l in m if isinstance(l,nn.Linear))-4 for m in ms),max(sum(isinstance(l,nn.Tanh) for l in m) for m in ms),accepted,error(ms,val),error(ms,test),error(ms,wide),error(ms,a)];rows.append(row);print(row,flush=True)
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--steps',type=int,default=200);p.add_argument('--tolerance',type=float,default=.05);p.add_argument('--out',default='counterexample_results.tsv');a=p.parse_args();rows=[]
 for s in range(a.seeds):rows+=run(s,a.steps,a.tolerance)
 with open(a.out,'w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['seed','mode','parameters','hidden','depth','accepted','validation_nrmse','test_nrmse','wide_nrmse','adversarial_nrmse']);w.writerows(rows)
