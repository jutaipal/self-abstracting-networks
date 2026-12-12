#!/usr/bin/env python3
"""Data-free local circuit replacement. One accepted substitution per run.
Dependencies: torch, numpy, networkx. Cost = nonzero trainable weights + biases.
Community selection uses activity-weighted undirected hidden graph only.
"""
import argparse,csv,copy,random
import numpy as np
import networkx as nx
import torch
from torch import nn

torch.set_num_threads(1)
D,H,K,O=12,24,12,4
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.a=nn.Linear(D,H);self.b=nn.Linear(H,K);self.c=nn.Linear(K,O)
  ma=torch.zeros(H,D);mb=torch.zeros(K,H);mc=torch.zeros(O,K)
  for i in range(4):
   ma[i*6:(i+1)*6,i*3:(i+1)*3]=1
   mb[i*3:(i+1)*3,i*6:(i+1)*6]=1;mc[i,i*3:(i+1)*3]=1
  # Sparse cross-module edges are allowed and trained.
  for i in range(4): mb[i*3,(i*6+6)%H]=1;mc[i,(i*3+3)%K]=1
  for n,m in [('ma',ma),('mb',mb),('mc',mc)]:self.register_buffer(n,m)
 def acts(self,x):
  h=torch.tanh(x@(self.a.weight*self.ma).T+self.a.bias)
  k=torch.tanh(h@(self.b.weight*self.mb).T+self.b.bias)
  return h,k
 def forward(self,x):return self.acts(x)[1]@(self.c.weight*self.mc).T+self.c.bias
 def cost(self):return int(sum(m.sum() for m in [self.ma,self.mb,self.mc]))+H+K+O

def noise(n,scale=1):return torch.randn(n,D).mul(scale).clamp(-3,3)
def fit(m,target,steps,source=noise):
 opt=torch.optim.Adam(m.parameters(),lr=.015)
 for _ in range(steps):
  x=source(128);loss=(m(x)-target(x).detach()).square().mean();opt.zero_grad();loss.backward();opt.step()
 return m

def community(t,x,seed):
 h,k=t.acts(x);g=nx.Graph();g.add_nodes_from(range(H+K))
 a=(t.b.weight*t.mb).abs()*h.std(0)
 for j,i in torch.nonzero(t.mb).tolist():g.add_edge(i,H+j,weight=float(a[j,i]))
 return sorted([sorted(s) for s in nx.community.louvain_communities(g,weight='weight',seed=seed)],key=len,reverse=True)

class Region:
 def __init__(self,t,nodes):
  self.t=t;self.i=[i for i in nodes if i<H];self.j=[i-H for i in nodes if i>=H];self.u=[i for i in range(H) if i not in self.i];self.v=[j for j in range(K) if j not in self.j]
  i,j,u,v=self.i,self.j,self.u,self.v
  self.xi=torch.where(t.ma[i].sum(0)>0)[0].tolist() if i else []
  self.ui=[q for q in u if j and t.mb[j,q].any()]
  self.vo=[q for q in v if i and t.mb[q,i].any()]
  self.oo=torch.where(t.mc[:,j].sum(1)>0)[0].tolist() if j else []
  self.nin=len(self.xi)+len(self.ui);self.nout=len(self.vo)+len(self.oo)
  self.oldcost=len(i)+len(j)+int(t.ma[i].sum()+t.mb[j].sum()+t.mb[self.vo][:,i].sum()+t.mc[:,j].sum())
 @torch.no_grad()
 def signals(self,x):
  t=self.t;h,k=t.acts(x)
  a=torch.cat([x[:,self.xi],h[:,self.ui]],1)
  b=torch.cat([h[:,self.i]@(t.b.weight*t.mb)[self.vo][:,self.i].T,k[:,self.j]@(t.c.weight*t.mc)[self.oo][:,self.j].T],1)
  return a,b
 @torch.no_grad()
 def output(self,x,m):
  t=self.t;h,_=t.acts(x);a,_=self.signals(x);b=m(a)
  p=h[:,self.u]@(t.b.weight*t.mb)[self.v][:,self.u].T+t.b.bias[self.v]
  if self.vo:p[:,[self.v.index(q) for q in self.vo]]+=b[:,:len(self.vo)]
  y=torch.tanh(p)@(t.c.weight*t.mc)[:,self.v].T+t.c.bias
  if self.oo:y[:,self.oo]+=b[:,len(self.vo):]
  return y

def candidate(d,o,width):
 layers=[]
 for w in width:layers.extend([nn.Linear(d,w),nn.Tanh()]);d=w
 return nn.Sequential(*layers,nn.Linear(d,o))
def cost(m):return sum(p.numel() for p in m.parameters())
def rmse(a,b,scale):return float((a-b).square().mean().sqrt()/scale)
def run(seed,steps,tol):
 torch.manual_seed(seed);random.seed(seed)
 # Generate independent compositional targets; train the larger masked network.
 truth=Net()
 with torch.no_grad():
  for p in truth.parameters():p.mul_(2)
  # Target has fewer active first-stage units; not disclosed to compression.
  for i in range(4):truth.mb[:,i*6+3:i*6+6]=0
  xtrain=noise(1024);ytrain=truth(xtrain)
 teacher=Net();opt=torch.optim.Adam(teacher.parameters(),lr=.015)
 for _ in range(1000):
  ix=torch.randint(1024,(128,));loss=(teacher(xtrain[ix])-ytrain[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
 del xtrain,ytrain,truth
 for p in teacher.parameters():p.requires_grad_(False)
 val=noise(2048);test=noise(8192);wide=noise(8192,2);yv=teacher(val);yt=teacher(test);yw=teacher(wide);scale=yv.square().mean().sqrt().clamp_min(1e-8)
 groups=community(teacher,noise(4096),seed);groups=[g for g in groups if len(g)>1]
 # Random groups matched for size and first/second-stage neuron counts.
 rng=random.Random(seed+100);randomgroups=[]
 for g in groups:
  ni=sum(i<H for i in g);nj=len(g)-ni;randomgroups.append(sorted(rng.sample(range(H),ni)+rng.sample(range(H,H+K),nj)))
 base=teacher.cost();rows=[]
 for mode,gs in [('community',groups),('random',randomgroups)]:
  best=(base,0.,0.,0.,0.,'',0,0);attempts=0;fits=0
  for nodes in gs:
   r=Region(teacher,nodes)
   if not r.nin or not r.nout:continue
   av,bv=r.signals(val);at,bt=r.signals(test);bs=bv.square().mean().sqrt().clamp_min(1e-8)
   for widths in [(1,),(2,),(3,),(4,),(2,2),(3,2),(4,2)]:
    attempts+=1;torch.manual_seed(seed*1000+attempts);m=candidate(r.nin,r.nout,widths);c=base-r.oldcost+cost(m)
    if c>=base:continue
    fits+=1;opt=torch.optim.Adam(m.parameters(),lr=.015)
    for _ in range(steps):
     a,b=r.signals(noise(128));loss=(m(a)-b).square().mean();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
     be=rmse(m(av),bv,bs);ge=rmse(r.output(val,m),yv,scale)
     if be<=tol and ge<=tol and c<best[0]:best=(c,ge,rmse(r.output(test,m),yt,scale),rmse(r.output(wide,m),yw,scale),rmse(m(at),bt,bs),str(widths),len(nodes),r.oldcost)
  rows.append([seed,mode,base,*best,attempts,fits]);print(rows[-1],flush=True)
 # Global magnitude pruning control: remove active weights, refit surviving ones on dreams.
 best=(base,0.,0.,0.,float('nan'),'',0,0);attempts=0
 for frac in [.1,.2,.3,.4,.5,.6,.7]:
  attempts+=1;m=copy.deepcopy(teacher)
  for p in m.parameters():p.requires_grad_(True)
  with torch.no_grad():
   entries=[]
   for l,mask in [(m.a,m.ma),(m.b,m.mb),(m.c,m.mc)]:
    for i,j in torch.nonzero(mask).tolist():entries.append((abs(float(l.weight[i,j])),mask,i,j))
   for _,mask,i,j in sorted(entries,key=lambda z:z[0])[:int(frac*len(entries))]:mask[i,j]=0
  fit(m,teacher,steps)
  with torch.no_grad():
   ge=rmse(m(val),yv,scale)
   if ge<=tol and m.cost()<best[0]:best=(m.cost(),ge,rmse(m(test),yt,scale),rmse(m(wide),yw,scale),float('nan'),str(frac),0,0)
 rows.append([seed,'pruning',base,*best,attempts,attempts]);print(rows[-1],flush=True)
 return rows

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--steps',type=int,default=350);p.add_argument('--tolerance',type=float,default=.05);p.add_argument('--out',default='community_results.tsv');a=p.parse_args()
 with open(a.out,'w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(['seed','method','original_cost','final_cost','validation_nrmse','test_nrmse','wide_nrmse','boundary_test_nrmse','candidate','region_size','region_old_cost','proposals','trained_candidates'])
  for s in range(a.seeds):w.writerows(run(s,a.steps,a.tolerance));f.flush()
