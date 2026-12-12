#!/usr/bin/env python3
"""Data-free convolutional channel merging along a partition-lattice path.
A small real-image benchmark (sklearn digits); no original examples used in compression.
"""
import argparse,csv,time,os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)
class CNN(nn.Module):
 def __init__(self,a=24,b=32,bn=False):
  super().__init__(); self.c1=nn.Conv2d(1,a,3,padding=1); self.c2=nn.Conv2d(a,b,3,padding=1); self.fc=nn.Linear(4*b,10); self.bn1=nn.BatchNorm2d(a) if bn else nn.Identity(); self.bn2=nn.BatchNorm2d(b) if bn else nn.Identity()
 def forward(self,x,stats=False):
  z1=self.c1(x); h=F.avg_pool2d(F.relu(self.bn1(z1)),2); z2=self.c2(h); h2=F.avg_pool2d(F.relu(self.bn2(z2)),2); y=self.fc(h2.flatten(1)); return (y,[z1,z2]) if stats else y
 def folded(self):
  m=CNN(self.c1.out_channels,self.c2.out_channels)
  with torch.no_grad():
   for c,bn,d in [(self.c1,self.bn1,m.c1),(self.c2,self.bn2,m.c2)]:
    s=bn.weight/(bn.running_var+bn.eps).sqrt(); d.weight.copy_(c.weight*s[:,None,None,None]); d.bias.copy_((c.bias-bn.running_mean)*s+bn.bias)
   m.fc.load_state_dict(self.fc.state_dict())
  return m.eval()
def train(m,x,y,steps,seed,dist=False):
 m.train(); g=torch.Generator().manual_seed(seed); opt=torch.optim.Adam(m.parameters(),lr=.004 if dist else .006); scale=y.square().mean().clamp_min(.01) if dist else 1
 for _ in range(steps):
  ix=torch.randint(len(x),(64,),generator=g); z=m(x[ix]); loss=(z-y[ix]).square().mean()/scale if dist else F.cross_entropy(z,y[ix]); opt.zero_grad(); loss.backward(); opt.step()
 return m.eval()
def dream(t,n,seed,steps):
 t.eval().requires_grad_(False); g=torch.Generator().manual_seed(seed); x=torch.rand(n,1,8,8,generator=g,requires_grad=True); c=torch.arange(n)%10; opt=torch.optim.Adam([x],lr=.045)
 for _ in range(steps):
  y,z=t(x,True); tv=(x[:,:,1:]-x[:,:,:-1]).square().mean()+(x[:,:,:,1:]-x[:,:,:,:-1]).square().mean(); loss=F.cross_entropy(y,c)+.3*tv
  for a,bn in zip(z,[t.bn1,t.bn2]):
   mu=a.mean((0,2,3)); var=a.var((0,2,3),unbiased=False); loss=loss+.15*((mu-bn.running_mean).square()+(var.sqrt()-(bn.running_var+1e-6).sqrt()).square()).mean()
  opt.zero_grad(); loss.backward(); opt.step()
  with torch.no_grad(): x.clamp_(0,1)
 x=x.detach(); j=torch.randperm(n,generator=g); mix=.3*torch.rand(n,1,1,1,generator=g); return ((1-mix)*x+mix*x[j]+.05*torch.randn(x.shape,generator=g)).clamp(0,1)
def arr(t): return t.detach().numpy().copy()
def merge(x,w,b,v,k,trace,layer,budget,seed,method):
 # A state is a partition of original channels. Cover edges unite two blocks.
 # Fit one ReLU to replace the summed per-offset downstream contributions.
 X=np.column_stack([x,np.ones(len(x),dtype=np.float32)]); A=np.column_stack([w,b]); H=np.maximum(X@A.T,0); pinv=np.linalg.pinv(X,rcond=1e-5); groups=[(i,) for i in range(len(b))]; acts=list(H.T.copy()); aa=list(A.copy()); vv=list(v.T.copy()); R=np.zeros((len(X),len(v)),np.float32); scale=max(np.mean((H@v.T)**2),1e-10); rng=np.random.default_rng(seed)
 while len(groups)>k:
  h=np.stack(acts); vnow=np.stack(vv); norms=np.linalg.norm(h,axis=1); imp=(norms*np.linalg.norm(vnow,axis=1))**2; sim=h@h.T/np.maximum(norms[:,None]*norms[None,:],1e-10); ii,jj=np.triu_indices(len(groups),1)
  if method=='random_merge': order=rng.permutation(len(ii))[:budget]
  else: order=np.argsort(np.minimum(imp[ii],imp[jj])*np.maximum(0,1-sim[ii,jj]**2))[:budget]
  old=float(np.mean(R*R)/scale); best=None
  for q in order:
   i,j=int(ii[q]),int(jj[q]); S=tuple(sorted(groups[i]+groups[j])); Y=H[:,S]@v[:,S].T; base=R-np.outer(acts[i],vv[i])-np.outer(acts[j],vv[j]); z=acts[i]+acts[j]; z=z/max(np.linalg.norm(z),1e-10)
   for _ in range(4):
    z=Y@(Y.T@z); z=z/max(np.linalg.norm(z),1e-10)
   a=pinv@z
   for c in (aa[i],aa[j],a,-a):
    f=np.maximum(X@c,0); d=f@f
    if d<1e-10: continue
    out=f@Y/d; r=base+np.outer(f,out); err=float(np.mean(r*r)/scale)
    if best is None or err<best[0]: best=(err,i,j,S,c,f,out,r)
  if best is None: raise RuntimeError('No valid edge')
  err,i,j,S,c,f,out,R=best; trace.append(dict(layer=layer,width=len(groups)-1,left=','.join(map(str,groups[i])),right=','.join(map(str,groups[j])),parent=','.join(map(str,S)),similarity=float(sim[i,j]),edge_delta=err-old,boundary_proxy_nrmse=err**.5))
  for l,new in [(groups,S),(acts,f),(aa,c),(vv,out)]: l[i]=new; del l[j]
 A=np.stack(aa); return A[:,:-1],A[:,-1],np.stack(vv).T
@torch.no_grad()
def patches(x,seed,n=768):
 p=F.unfold(x,3,padding=1).transpose(1,2).reshape(-1,9*x.shape[1]); g=torch.Generator().manual_seed(seed); return arr(p[torch.randperm(len(p),generator=g)[:n]])
def compress(t,x,a,b,method,trace,seed,budget):
 m=CNN(a,b)
 if method=='distill': return m
 w1=arr(t.c1.weight).reshape(-1,9); b1=arr(t.c1.bias); w2=arr(t.c2.weight); b2=arr(t.c2.bias); w3=arr(t.fc.weight).reshape(10,-1,4); b3=arr(t.fc.bias)
 x1=patches(x,seed); v=w2.transpose(0,2,3,1).reshape(-1,len(b1))
 if method in ('hasse','random_merge'): w1,b1,v=merge(x1,w1,b1,v,a,trace,1,budget,seed,method)
 else:
  H=np.maximum(x1@w1.T+b1,0); s=np.linalg.norm(H,axis=0)*np.linalg.norm(v,axis=0); i=np.sort(np.argsort(s)[-a:]); w1,b1,v=w1[i],b1[i],v[:,i]
 w2=v.reshape(len(b2),3,3,a).transpose(0,3,1,2).copy()
 with torch.no_grad():
  m.c1.weight.copy_(torch.from_numpy(w1.reshape(a,1,3,3))); m.c1.bias.copy_(torch.from_numpy(b1)); h=F.avg_pool2d(F.relu(m.c1(x)),2)
 x2=patches(h,seed+1); v=w3.transpose(0,2,1).reshape(-1,len(b2)); w2=w2.reshape(len(b2),-1)
 if method in ('hasse','random_merge'): w2,b2,v=merge(x2,w2,b2,v,b,trace,2,budget,seed+1,method)
 else:
  H=np.maximum(x2@w2.T+b2,0); s=np.linalg.norm(H,axis=0)*np.linalg.norm(v,axis=0); j=np.sort(np.argsort(s)[-b:]); w2,b2,v=w2[j],b2[j],v[:,j]
 with torch.no_grad():
  m.c2.weight.copy_(torch.from_numpy(w2.reshape(b,a,3,3))); m.c2.bias.copy_(torch.from_numpy(b2)); m.fc.weight.copy_(torch.from_numpy(v.reshape(10,4,b).transpose(0,2,1).copy().reshape(10,4*b))); m.fc.bias.copy_(torch.from_numpy(b3))
 return m
@torch.no_grad()
def assess(m,x,y,d,v):
 z=m(x); q=m(d); return float((z.argmax(1)==y).float().mean()),float(((q-v).square().mean()/v.square().mean()).sqrt())
def write(path,rows):
 with open(path,'w') as f: w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=3); p.add_argument('--seed-start',type=int,default=0); p.add_argument('--steps',type=int,default=300); p.add_argument('--teacher-steps',type=int,default=450); p.add_argument('--dream-steps',type=int,default=60); p.add_argument('--dreams',type=int,default=384); p.add_argument('--train',type=int,default=600); p.add_argument('--budget',type=int,default=8); p.add_argument('--widths',nargs='+',default=['12,16','6,8']); p.add_argument('--methods',nargs='+',default=['hasse','prune','distill','random_merge','staged_prune']); p.add_argument('--output',default='hasse_cnn_results.tsv'); args=p.parse_args(); raw=load_digits(); X=torch.tensor(raw.images[:,None]/16,dtype=torch.float32); Y=torch.tensor(raw.target); rows=[]; traces=[]
 for seed in range(args.seed_start,args.seed_start+args.seeds):
  torch.manual_seed(seed); tr,te=train_test_split(np.arange(len(X)),train_size=args.train,stratify=raw.target,random_state=seed); teacher=train(CNN(bn=True),X[tr],Y[tr],args.teacher_steps,seed); d=dream(teacher,args.dreams,seed+100,args.dream_steps); val=dream(teacher,160,seed+200,args.dream_steps); t=teacher.folded().requires_grad_(False); yd=t(d).detach(); yv=t(val).detach(); assert torch.allclose(teacher(val),yv,atol=3e-5,rtol=1e-4)
  def record(m,method,a,b,stage,sec):
   acc,err=assess(m,X[te],Y[te],val,yv); row=dict(seed=seed,method=method,width1=a,width2=b,parameters=sum(p.numel() for p in m.parameters()),stage=stage,accuracy=acc,dream_nrmse=err,seconds=sec,steps=args.steps); rows.append(row); print(row,flush=True); write(args.output,rows)
  record(t,'teacher',24,32,'final',0)
  for pair in args.widths:
   a,b=map(int,pair.split(','))
   for method in args.methods:
    torch.manual_seed(seed+500); start=time.perf_counter(); trace=[]; remain=args.steps
    if method=='staged_prune':
     m=compress(t,d[:128],round((24+a)/2),round((32+b)/2),'prune',[],seed+800,args.budget); train(m,d,yd,args.steps//2,seed+900,True); remain-=args.steps//2; m=compress(m,d[:128],a,b,'prune',[],seed+801,args.budget)
    else: m=compress(t,d[:128],a,b,method,trace,seed+800,args.budget)
    traces.extend(dict(seed=seed,method=method,target1=a,target2=b,**r) for r in trace)
    if traces: write(args.output.replace('.tsv','_trace.tsv'),traces)
    record(m,method,a,b,'initial',time.perf_counter()-start); train(m,d,yd,remain,seed+900,True); record(m,method,a,b,'final',time.perf_counter()-start)
if __name__=='__main__':
 with threadpool_limits(limits=1): main()
