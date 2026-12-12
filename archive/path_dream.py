#!/usr/bin/env python3
"""Beam search over local rewrites and reversible pruning. Requires previous two scripts."""
import argparse,copy,csv
import torch,networkx as nx
from iterative_dream_fast import Graph,Region,groups,train_teacher,outputs,D,noise,candidate,cost,rmse
from torch import nn
torch.set_num_threads(1)
class Packed(nn.Module):
 def __init__(self,g):
  super().__init__();self.layers=nn.ModuleList();self.spec=[]
  for layer in nx.topological_generations(g.g):
   js=[j for j in layer if j>=D]
   if not js:continue
   src=sorted({i for j in js for i in g.g.predecessors(j)})
   m=nn.Linear(len(src),len(js));mask=torch.zeros_like(m.weight)
   with torch.no_grad():
    m.weight.zero_()
    for k,j in enumerate(js):
     m.bias[k]=g.b[str(j)]
     for l,i in enumerate(src):
      if g.g.has_edge(i,j):mask[k,l]=1;m.weight[k,l]=g.w[f'{i}_{j}']
   m.register_buffer('mask',mask);self.layers.append(m);self.spec.append((src,js,torch.tensor([g.g.nodes[j]['act'] for j in js],dtype=torch.bool)))
 def forward(self,x):
  a={i:x[:,i] for i in range(D)}
  for m,(src,js,act) in zip(self.layers,self.spec):
   z=(torch.stack([a[i] for i in src],1)@(m.weight*m.mask).T if src else x.new_zeros((len(x),len(js))))+m.bias
   a.update(zip(js,torch.where(act,z.tanh(),z).unbind(1)))
  return torch.stack([a[j] for j in outputs],1)
 @torch.no_grad()
 def export(self,g):
  for m,(src,js,_) in zip(self.layers,self.spec):
   for k,j in enumerate(js):
    g.b[str(j)].copy_(m.bias[k])
    for l,i in enumerate(src):
     if g.g.has_edge(i,j):g.w[f'{i}_{j}'].copy_(m.weight[k,l])
  return g

def run(seed,args):
 t=train_teacher(seed);torch.manual_seed(seed+9876)
 val=noise(2048);test=noise(8192);wide=noise(8192,2);dream=noise(4096)
 with torch.no_grad():yv=t(val);yt=t(test);yw=t(wide);yd=t(dream);scale=yv.square().mean().sqrt().clamp_min(1e-8)
 def err(g,x=val,y=yv):
  with torch.no_grad():return rmse(g(x),y,scale)
 def refit(g,tag):
  gen=torch.Generator().manual_seed(tag);m=Packed(g);opt=torch.optim.Adam(m.parameters(),lr=.01)
  for _ in range(args.steps):
   ix=torch.randint(len(dream),(128,),generator=gen);loss=(m(dream[ix])-yd[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
  return m.export(g)
 def sig(g):return tuple(sorted(g.g.edges)),tuple(sorted(g.g.nodes))
 rows=[];trace=[]
 for mode in args.modes.split(','):
  beam=[(t,0.,'start',None)];best=beam[0];fits=0;updates=0;history=set()
  width=1 if mode=='greedy_prune' else args.beam
  for r in range(args.rounds):
   pool=list(beam);seen={sig(q[0]) for q in pool}
   for g,ge,path,parent in beam:
    tag=seed*100000+r*1000+123
    ranked=sorted(g.g.edges,key=lambda e:abs(float(g.w[f'{e[0]}_{e[1]}'].detach())))
    props=[]
    for frac in [.08,.18,.30,.45]:
     h=copy.deepcopy(g)
     for i,j in ranked[:max(1,int(frac*len(ranked)))]:h.remove_edge(i,j)
     h.clean();props.append((h,f'P{frac:.2f}'))
    if mode in ('beam_hybrid','forward_backward'):
     with torch.no_grad():ad=g(dream,True);av=g(val,True)
     for s in groups(g,dream,seed+r):
      reg=Region(g,s)
      if not reg.valid:continue
      a,b=reg.data(g,ad);v,z=reg.data(g,av);bs=z.square().mean().sqrt().clamp_min(1e-8)
      for widths in [(1,),(2,),(3,),(2,2),(3,2),(4,)]:
       torch.manual_seed(tag+sum(s)*13+sum(widths)*19+len(widths));m=candidate(len(reg.ins),len(reg.out),widths)
       if cost(m)-len(reg.out)>=reg.cost:continue
       fits+=1;updates+=args.steps;opt=torch.optim.Adam(m.parameters(),lr=.018);gen=torch.Generator().manual_seed(tag)
       for _ in range(args.steps):
        ix=torch.randint(len(a),(128,),generator=gen);loss=(m(a[ix])-b[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
       with torch.no_grad():be=rmse(m(v),z,bs)
       if be<=args.tolerance:props.append((reg.replace(g,m),f'R{len(s)}:{widths}'))
    if mode=='forward_backward' and parent is not None:
     lost=[(i,j) for i,j in parent.g.edges if i in g.g and j in g.g and not g.g.has_edge(i,j) and not nx.has_path(g.g,j,i)]
     lost.sort(key=lambda e:abs(float(parent.w[f'{e[0]}_{e[1]}'].detach())),reverse=True)
     if lost:
      h=copy.deepcopy(g)
      for i,j in lost[:max(1,len(lost)//2)]:
       if not nx.has_path(h.g,j,i):h.edge(i,j,parent.w[f'{i}_{j}'])
      props.append((h,'Brestore'))
    for h,op in props:
     key=sig(h)
     if key in seen:continue
     seen.add(key);fits+=1;updates+=args.steps;h=refit(h,tag);e=err(h)
     trace.append([seed,mode,r+1,g.cost(),h.cost(),e,op,path+'/'+op,int(e<=args.tolerance)])
     if e<=args.tolerance:pool.append((h,e,path+'/'+op,g))
   pool.sort(key=lambda q:(q[0].cost(),q[1]));best=min([best]+pool,key=lambda q:(q[0].cost(),q[1]));new=[pool[0]]
   rest=sorted(pool[1:],key=lambda q:q[0].cost()+args.slack*q[1]/args.tolerance)
   if mode=='forward_backward' and width>2:
    back=[q for q in rest if q[2].endswith('Brestore')]
    if back:new.append(back[0])
   for q in rest:
    if len(new)>=width:break
    if all(sig(q[0])!=sig(z[0]) for z in new):new.append(q)
   beam=new
   print(seed,mode,r+1,'best',best[0].cost(),round(best[1],5),'beam',[q[0].cost() for q in beam],flush=True)
  g,e,path,_=best;row=[seed,mode,t.cost(),g.cost(),e,err(g,test,yt),err(g,wide,yw),fits,updates,nx.dag_longest_path_length(g.g),path];rows.append(row);print('RESULT',row,flush=True)
 return rows,trace
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed-start',type=int,default=0);p.add_argument('--seeds',type=int,default=1);p.add_argument('--steps',type=int,default=200);p.add_argument('--rounds',type=int,default=6);p.add_argument('--beam',type=int,default=3);p.add_argument('--slack',type=float,default=30);p.add_argument('--tolerance',type=float,default=.05);p.add_argument('--modes',default='greedy_prune,beam_prune,beam_hybrid,forward_backward');p.add_argument('--out',default='path_results.tsv');a=p.parse_args()
 with open(a.out,'w') as f,open(a.out.replace('.tsv','_trace.tsv'),'w') as q:
  w=csv.writer(f,delimiter='\t');v=csv.writer(q,delimiter='\t');w.writerow(['seed','method','original_cost','final_cost','validation_nrmse','test_nrmse','wide_nrmse','fits','gradient_updates','depth','path']);v.writerow(['seed','method','round','parent_cost','candidate_cost','validation_nrmse','operation','path','feasible'])
  for seed in range(a.seed_start,a.seed_start+a.seeds):
   rows,trace=run(seed,a);w.writerows(rows);v.writerows(trace);f.flush();q.flush()
