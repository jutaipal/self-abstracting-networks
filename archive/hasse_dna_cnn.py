#!/usr/bin/env python3
"""Data-free Hasse channel merging on a synthetic DNA motif grammar.
Requires hasse_cnn.py, torch, numpy, scikit-learn, threadpoolctl.
"""
import argparse,time,os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from hasse_cnn import merge,arr,write
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)
L=48; K1=7; K2=11; W=24; CL=5; MOTIFS=['CCGGAA','TGACTCA']; BASE='ACGT'
def variants(m,held):
 a=[BASE.index(b) for b in m];out=[]
 for i in range(len(a)):
  for b in range(4):
   if b!=a[i] and ((i+b)%3==0)==held:
    q=a.copy();q[i]=b;out.append(q)
 if not held:out.append(a)
 return out
def onehot(x):return F.one_hot(torch.as_tensor(x),4).float().transpose(1,2)
def data(n,seed,held=False):
 r=np.random.default_rng(seed);x=r.integers(0,4,(n,L));y=r.integers(0,CL,n);vv=[variants(m,held) for m in MOTIFS]
 for i,c in enumerate(y):
  if c==0:continue
  p=int(r.integers(2,17));q=p+int(r.integers(7,10)) if c==3 else int(r.integers(32,40))
  if c==1:p=int(r.integers(1,L-7));x[i,p:p+6]=vv[0][r.integers(len(vv[0]))]
  elif c==2:q=int(r.integers(1,L-7));x[i,q:q+7]=vv[1][r.integers(len(vv[1]))]
  else:x[i,p:p+6]=vv[0][r.integers(len(vv[0]))];x[i,q:q+7]=vv[1][r.integers(len(vv[1]))]
 return onehot(x),torch.tensor(y)
class CNN(nn.Module):
 def __init__(self,a=W,b=W,bn=False):
  super().__init__();self.c1=nn.Conv1d(4,a,K1,padding=K1//2);self.c2=nn.Conv1d(a,b,K2,padding=K2//2);self.fc=nn.Linear(2*b,CL);self.bn1=nn.BatchNorm1d(a) if bn else nn.Identity();self.bn2=nn.BatchNorm1d(b) if bn else nn.Identity()
 def forward(self,x,stats=False):
  z1=self.c1(x);h=F.relu(self.bn1(z1));z2=self.c2(h);j=F.relu(self.bn2(z2));y=self.fc(torch.cat([j.amax(2),j.mean(2)],1));return (y,[z1,z2]) if stats else y
 def folded(self):
  m=CNN(self.c1.out_channels,self.c2.out_channels)
  with torch.no_grad():
   for c,bn,d in [(self.c1,self.bn1,m.c1),(self.c2,self.bn2,m.c2)]:
    s=bn.weight/(bn.running_var+bn.eps).sqrt();d.weight.copy_(c.weight*s[:,None,None]);d.bias.copy_((c.bias-bn.running_mean)*s+bn.bias)
   m.fc.load_state_dict(self.fc.state_dict())
  return m.eval()
def train(m,x,y,steps,seed,dist=False):
 m.train();g=torch.Generator().manual_seed(seed);opt=torch.optim.Adam(m.parameters(),lr=.004 if dist else .006);scale=y.square().mean().clamp_min(.01) if dist else 1
 for _ in range(steps):
  ix=torch.randint(len(x),(64,),generator=g);z=m(x[ix]);loss=(z-y[ix]).square().mean()/scale if dist else F.cross_entropy(z,y[ix]);opt.zero_grad();loss.backward();opt.step()
 return m.eval()
def dream(t,n,seed,steps):
 t.eval().requires_grad_(False);g=torch.Generator().manual_seed(seed);p=torch.randn(n,4,L,generator=g,requires_grad=True);c=torch.arange(n)%CL;opt=torch.optim.Adam([p],lr=.12)
 for i in range(steps):
  x=(p/(1-.7*i/max(steps-1,1))).softmax(1);hard=onehot(x.argmax(1));x=x+(hard-x).detach();y,z=t(x,True);loss=F.cross_entropy(y,c)
  for a,bn in zip(z,[t.bn1,t.bn2]):
   mu=a.mean((0,2));var=a.var((0,2),unbiased=False);loss=loss+.2*((mu-bn.running_mean).square()+(var.sqrt()-(bn.running_var+1e-6).sqrt()).square()).mean()
  opt.zero_grad();loss.backward();opt.step()
 return torch.cat([onehot(p.detach().argmax(1)),onehot(torch.randint(4,(n//2,L),generator=g))])
@torch.no_grad()
def patches(x,k,seed,n=512):
 p=F.pad(x,(k//2,k//2)).unfold(2,k,1).permute(0,2,1,3).reshape(-1,k*x.shape[1]);g=torch.Generator().manual_seed(seed);return arr(p[torch.randperm(len(p),generator=g)[:n]])
def reduce_layer(x,w,b,v,k,trace,layer,budget,seed,method):
 if method in ('hasse','random_merge'):return merge(x,w,b,v,k,trace,layer,budget,seed,method)
 H=np.maximum(x@w.T+b,0);s=np.linalg.norm(H,axis=0)*np.linalg.norm(v,axis=0);i=np.sort(np.argsort(s)[-k:]);return w[i],b[i],v[:,i]
def compress(t,x,a,b,method,trace,seed,budget):
 m=CNN(a,b)
 if method=='distill':return m
 w1=arr(t.c1.weight).reshape(-1,4*K1);b1=arr(t.c1.bias);w2=arr(t.c2.weight);b2=arr(t.c2.bias);w3=arr(t.fc.weight).reshape(CL,2,-1);b3=arr(t.fc.bias)
 w1,b1,v=reduce_layer(patches(x,K1,seed),w1,b1,w2.transpose(0,2,1).reshape(-1,len(b1)),a,trace,1,budget,seed,method);w2=v.reshape(len(b2),K2,a).transpose(0,2,1).copy()
 with torch.no_grad():
  m.c1.weight.copy_(torch.from_numpy(w1.reshape(a,4,K1)));m.c1.bias.copy_(torch.from_numpy(b1));h=F.relu(m.c1(x))
 w2,b2,v=reduce_layer(patches(h,K2,seed+1),w2.reshape(len(b2),-1),b2,w3.reshape(CL*2,-1),b,trace,2,budget,seed+1,method)
 with torch.no_grad():
  m.c2.weight.copy_(torch.from_numpy(w2.reshape(b,a,K2)));m.c2.bias.copy_(torch.from_numpy(b2));m.fc.weight.copy_(torch.from_numpy(v.reshape(CL,2*b)));m.fc.bias.copy_(torch.from_numpy(b3))
 return m
@torch.no_grad()
def motif_auc(m,seed):
 rng=np.random.default_rng(seed);n=512;bg=rng.integers(0,4,(n,L));result=[]
 for motif in MOTIFS:
  pos=bg.copy();v=variants(motif,True);start=L//2-len(motif)//2
  for i in range(n):pos[i,start:start+len(motif)]=v[rng.integers(len(v))]
  h=F.relu(m.c1(onehot(np.concatenate([bg,pos]))))[:,:,start-1:start+len(motif)+1].amax(2).numpy();result.append(max(roc_auc_score(np.r_[np.zeros(n),np.ones(n)],h[:,j]) for j in range(h.shape[1])))
 return result
def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--seed-start',type=int,default=0);p.add_argument('--teacher-steps',type=int,default=650);p.add_argument('--steps',type=int,default=350);p.add_argument('--dreams',type=int,default=256);p.add_argument('--dream-steps',type=int,default=60);p.add_argument('--widths',nargs='+',default=['12,12','8,8']);p.add_argument('--methods',nargs='+',default=['hasse','prune','distill','random_merge']);p.add_argument('--budget',type=int,default=8);p.add_argument('--output',default='hasse_dna_results.tsv');args=p.parse_args();rows=[];traces=[]
 for seed in range(args.seed_start,args.seed_start+args.seeds):
  torch.manual_seed(seed);x,y=data(5000,seed);teacher=train(CNN(bn=True),x,y,args.teacher_steps,seed);del x,y
  d=dream(teacher,args.dreams,seed+100,args.dream_steps);val=dream(teacher,128,seed+200,args.dream_steps);t=teacher.folded().requires_grad_(False);yd=t(d);yv=t(val);assert torch.allclose(teacher(val),yv,atol=5e-5,rtol=1e-4)
  xt,yt=data(2000,seed+300,True);xi,yi=data(2000,seed+400,False)
  def record(m,method,a,b,sec):
   with torch.no_grad():
    z=m(xt);zi=m(xi);q=m(val);aa,bb=motif_auc(m,seed+600);row=dict(seed=seed,method=method,width1=a,width2=b,parameters=sum(p.numel() for p in m.parameters()),held_accuracy=float((z.argmax(1)==yt).float().mean()),iid_accuracy=float((zi.argmax(1)==yi).float().mean()),dream_nrmse=float(((q-yv).square().mean()/yv.square().mean()).sqrt()),motif_A_auc=aa,motif_B_auc=bb,seconds=sec,steps=args.steps);rows.append(row);print(row,flush=True);write(args.output,rows)
  record(t,'teacher',W,W,0)
  for pair in args.widths:
   a,b=map(int,pair.split(','))
   for method in args.methods:
    torch.manual_seed(seed+500);start=time.perf_counter();trace=[];m=compress(t,d,a,b,method,trace,seed+800,args.budget);train(m,d,yd,args.steps,seed+900,True);record(m,method,a,b,time.perf_counter()-start)
    traces.extend(dict(seed=seed,method=method,target1=a,target2=b,**r) for r in trace)
    if traces:write(args.output.replace('.tsv','_trace.tsv'),traces)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
