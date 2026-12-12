#!/usr/bin/env python3
"""Iterative data-free graph compression. Requires community_dream.py, torch, networkx.
Cost counts active edge weights and biases, not literal MDL bits.
"""
import argparse, copy, csv, random
import torch, networkx as nx
from torch import nn
from community_dream import Net, noise, candidate, cost, rmse, D,H,K,O

torch.set_num_threads(1)
class Graph(nn.Module):
 def __init__(self):
  super().__init__(); self.g=nx.DiGraph(); self.w=nn.ParameterDict(); self.b=nn.ParameterDict(); self.next=D+H+K+O
 def edge(self,i,j,w):
  self.g.add_edge(i,j); self.w[f'{i}_{j}']=nn.Parameter(torch.as_tensor(w).detach().clone().float())
 def node(self,i,b,act):
  self.g.add_node(i,act=act); self.b[str(i)]=nn.Parameter(torch.as_tensor(b).detach().clone().float())
 def forward(self,x,acts=False):
  a={i:x[:,i] for i in range(D)}
  for layer in nx.topological_generations(self.g):
   js=[j for j in layer if j>=D]
   if not js:continue
   src=sorted({i for j in js for i in self.g.predecessors(j)})
   z=torch.stack([self.b[str(j)] for j in js]).expand(len(x),-1)
   if src:
    zero=x.new_zeros(())
    w=torch.stack([torch.stack([self.w[f'{i}_{j}'] if self.g.has_edge(i,j) else zero for i in src]) for j in js])
    z=z+torch.stack([a[i] for i in src],1)@w.T
   for k,j in enumerate(js):a[j]=z[:,k].tanh() if self.g.nodes[j]['act'] else z[:,k]
  return a if acts else torch.stack([a[j] for j in outputs],1)
 def remove_edge(self,i,j):self.g.remove_edge(i,j);del self.w[f'{i}_{j}']
 def remove_node(self,j):
  for i,k in list(self.g.in_edges(j))+list(self.g.out_edges(j)):self.remove_edge(i,k)
  self.g.remove_node(j);del self.b[str(j)]
 def clean(self):
  keep=set(outputs)
  for j in outputs:keep.update(nx.ancestors(self.g,j))
  for j in list(self.g):
   if j>=D and j not in keep:self.remove_node(j)
 def cost(self):return len(self.w)+len(self.b)
outputs=list(range(D+H+K,D+H+K+O))
def convert(t):
 g=Graph();g.g.add_nodes_from(range(D))
 for l,mask,src,dst,act in [(t.a,t.ma,0,D,True),(t.b,t.mb,D,D+H,True),(t.c,t.mc,D+H,D+H+K,False)]:
  for j,b in enumerate(l.bias):g.node(dst+j,b,act)
  for j,i in torch.nonzero(mask).tolist():g.edge(src+i,dst+j,l.weight[j,i])
 return g

def train_teacher(seed):
 torch.manual_seed(seed);truth=Net()
 with torch.no_grad():
  for p in truth.parameters():p.mul_(2)
  for i in range(4):truth.mb[:,i*6+3:i*6+6]=0
  x=noise(1024);y=truth(x)
 t=Net();opt=torch.optim.Adam(t.parameters(),lr=.015)
 for _ in range(1000):
  ix=torch.randint(1024,(128,));loss=(t(x[ix])-y[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
 return convert(t)

@torch.no_grad()
def groups(g,x,seed):
 a=g(x,True);u=nx.Graph();u.add_nodes_from(j for j in g.g if j>=D and j not in outputs)
 for i,j in g.g.edges:
  if i in u and j in u:u.add_edge(i,j,weight=max(1e-10,float(g.w[f'{i}_{j}'].abs()*a[i].std())))
 if not u.number_of_edges():return []
 return [set(s) for s in nx.community.louvain_communities(u,seed=seed,weight='weight') if len(s)>1]

class Region:
 def __init__(self,g,s):
  self.s=s;self.ins=sorted({i for i,j in g.g.in_edges(s) if i not in s});self.out=sorted({j for i,j in g.g.out_edges(s) if j not in s});self.edges=[(i,j) for i,j in g.g.edges if i in s or j in s];self.cost=len(s)+len(self.edges)
  # A replacement must not create cycles via exterior paths.
  exterior=g.g.copy();exterior.remove_nodes_from(s)
  self.valid=bool(self.ins and self.out) and not any(i==j or nx.has_path(exterior,j,i) for i in self.ins for j in self.out)
 @torch.no_grad()
 def data(self,g,a):
  x=torch.stack([a[i] for i in self.ins],1);y=torch.stack([sum(a[i]*g.w[f'{i}_{j}'] for i in g.g.predecessors(j) if i in self.s) for j in self.out],1);return x,y
 def replace(self,g,m):
  h=copy.deepcopy(g)
  for j in self.s:h.remove_node(j)
  prev=self.ins;layers=[l for l in m if isinstance(l,nn.Linear)]
  # Last layer is linear contribution to exterior preactivation: fold its bias into existing boundary bias.
  for l in layers[:-1]:
   ids=list(range(h.next,h.next+l.out_features));h.next+=len(ids)
   for j,b in zip(ids,l.bias):h.node(j,b,True)
   for k,j in enumerate(ids):
    for z,i in enumerate(prev):h.edge(i,j,l.weight[k,z])
   prev=ids
  l=layers[-1]
  for k,j in enumerate(self.out):
   h.b[str(j)].data.add_(l.bias[k].detach())
   for z,i in enumerate(prev):
    if h.g.has_edge(i,j):h.w[f'{i}_{j}'].data.add_(l.weight[k,z].detach())
    else:h.edge(i,j,l.weight[k,z])
  h.clean();return h

def run(seed,steps,rounds,tol):
 t=train_teacher(seed);torch.manual_seed(seed+10000);val=noise(2048);test=noise(8192);wide=noise(8192,2);dream=noise(4096)
 with torch.no_grad():yv=t(val);yt=t(test);yw=t(wide);scale=yv.square().mean().sqrt().clamp_min(1e-8)
 def err(g,x,y):
  with torch.no_grad():return rmse(g(x),y,scale)
 rows=[];trace=[]
 for mode in ['prune','community','hybrid']:
  g=copy.deepcopy(t);attempts=0;accepted=0
  for r in range(rounds):
   before=g.cost();best=g;kind='none';boundary=float('nan')
   if mode in ('community','hybrid'):
    with torch.no_grad():av=g(val,True);ad=g(dream,True)
    for s in groups(g,dream,seed+r):
     reg=Region(g,s)
     if not reg.valid:continue
     a,b=reg.data(g,ad);v,z=reg.data(g,av);bs=z.square().mean().sqrt().clamp_min(1e-8)
     for widths in [(1,),(2,),(3,),(4,),(2,2),(3,2)]:
      m=candidate(len(reg.ins),len(reg.out),widths)
      if cost(m)-len(reg.out)>=reg.cost:continue
      attempts+=1;opt=torch.optim.Adam(m.parameters(),lr=.02)
      for _ in range(steps):
       ix=torch.randint(len(a),(128,));loss=(m(a[ix])-b[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
      with torch.no_grad():be=rmse(m(v),z,bs)
      if be>tol:continue
      h=reg.replace(g,m)
      if h.cost()<best.cost() and err(h,val,yv)<=tol:best=h;kind='replace';boundary=be
   if mode in ('prune','hybrid'):
    # Pruning competes with replacements from the same current graph.
    ranked=sorted(g.g.edges,key=lambda e:abs(float(g.w[f'{e[0]}_{e[1]}'].detach())))
    for frac in [.05,.15,.3,.5]:
     h=copy.deepcopy(g)
     for i,j in ranked[:max(1,int(frac*len(ranked)))]:h.remove_edge(i,j)
     h.clean();attempts+=1
     if h.cost()>=best.cost():continue
     opt=torch.optim.Adam(h.parameters(),lr=.01)
     for _ in range(steps):
      x=noise(128)
      with torch.no_grad():y=t(x)
      loss=(h(x)-y).square().mean();opt.zero_grad();loss.backward();opt.step()
     if err(h,val,yv)<=tol:best=h;kind='prune';boundary=float('nan')
   g=best;trace.append([seed,mode,r+1,before,g.cost(),kind,err(g,val,yv),boundary]);print(trace[-1],flush=True)
   if g.cost()==before:break
   accepted+=1
  rows.append([seed,mode,t.cost(),g.cost(),err(g,val,yv),err(g,test,yt),err(g,wide,yw),accepted,attempts,nx.dag_longest_path_length(g.g)]);print('RESULT',rows[-1],flush=True)
 return rows,trace
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=2);p.add_argument('--seed-start',type=int,default=0);p.add_argument('--steps',type=int,default=150);p.add_argument('--rounds',type=int,default=5);p.add_argument('--tolerance',type=float,default=.05);p.add_argument('--out',default='iterative_results.tsv');args=p.parse_args()
 with open(args.out,'w') as f,open(args.out.replace('.tsv','_trace.tsv'),'w') as q:
  w=csv.writer(f,delimiter='\t');v=csv.writer(q,delimiter='\t');w.writerow(['seed','method','original_cost','final_cost','validation_nrmse','test_nrmse','wide_nrmse','accepted','attempts','depth']);v.writerow(['seed','method','round','before','after','operation','validation_nrmse','boundary_nrmse'])
  for seed in range(args.seed_start,args.seed_start+args.seeds):
   rows,trace=run(seed,args.steps,args.rounds,args.tolerance);w.writerows(rows);v.writerows(trace);f.flush();q.flush()
