#!/usr/bin/env python3
"""Data-free partition-lattice traversal on trained ReLU digit classifiers.
Leaves are hidden neurons; a union is approximated by a new ReLU neuron.
Edges are scored by change in next-layer preactivation error. Activity
similarity prioritizes proposals. Compression never reads original examples.
"""
import argparse,csv,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.set_num_threads(1)
class Net(nn.Module):
    def __init__(self,a=64,b=32):
        super().__init__(); self.l1=nn.Linear(64,a); self.l2=nn.Linear(a,b); self.l3=nn.Linear(b,10)
    def forward(self,x): return self.l3(F.relu(self.l2(F.relu(self.l1(x)))))
def train(m,x,y,steps,seed,distill=False):
    g=torch.Generator().manual_seed(seed); opt=torch.optim.Adam(m.parameters(),lr=.004 if distill else .008)
    scale=y.square().mean().clamp_min(.01) if distill else 1
    for step in range(steps):
        ix=torch.randint(len(x),(128,),generator=g); z=m(x[ix]); loss=(z-y[ix]).square().mean()/scale if distill else F.cross_entropy(z,y[ix]); opt.zero_grad(); loss.backward(); opt.step()
    return m
def dream(m,n,seed):
    # Model inversion from random starts with an image smoothness prior.
    g=torch.Generator().manual_seed(seed); x=torch.rand(n,64,generator=g,requires_grad=True); c=torch.arange(n)%10
    opt=torch.optim.Adam([x],lr=.045)
    for _ in range(80):
        p=x.reshape(-1,8,8); tv=(p[:,1:]-p[:,:-1]).square().mean()+(p[:,:,1:]-p[:,:,:-1]).square().mean()
        loss=F.cross_entropy(m(x),c)+.35*tv+.07*x.square().mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): x.clamp_(0,1)
    x=x.detach(); j=torch.randperm(n,generator=g); mix=torch.rand(n,1,generator=g)*.35
    return ((1-mix)*x+mix*x[j]+.10*torch.randn(n,64,generator=g)).clamp(0,1)
def arrays(layer): return layer.weight.detach().numpy().copy(),layer.bias.detach().numpy().copy()
def put(layer,w,b):
    with torch.no_grad(): layer.weight.copy_(torch.from_numpy(w)); layer.bias.copy_(torch.from_numpy(b))
def merge_layer(x,w,b,v,k,trace,layer,proposal_budget=16):
    x=np.ascontiguousarray(x,dtype=np.float64); w=w.astype(float); b=b.astype(float); v=v.astype(float)
    H=np.maximum(x@w.T+b,0); X=np.column_stack([x,np.ones(len(x))]); pinv=np.linalg.pinv(X,rcond=1e-6)
    groups=[(i,) for i in range(len(b))]; A=[np.r_[w[i],b[i]] for i in range(len(b))]; B=[v[:,i] for i in range(len(b))]; acts=[H[:,i] for i in range(len(b))]
    total=H@v.T; residual=np.zeros_like(total); norm=max(np.mean(total**2),1e-12)
    def fit(S,i,j):
        Y=H[:,S]@v[:,S].T
        _,q=np.linalg.eigh(Y.T@Y); z=Y@q[:,-1]; alpha=pinv@z
        opts=[alpha,-alpha,A[i],A[j]]; best=None
        base=residual-np.outer(acts[i],B[i])-np.outer(acts[j],B[j])
        for a in opts:
            h=np.maximum(X@a,0); d=h@h
            if d<1e-12: continue
            out=(h@Y)/d; r=base+np.outer(h,out)
            err=np.mean(r*r)/norm
            if best is None or err<best[0]: best=(err,a,out,h,r)
        return best
    while len(groups)>k:
        m=len(groups); hh=np.array(acts); bb=np.array(B); hn=np.linalg.norm(hh,axis=1); bn=np.linalg.norm(bb,axis=1)
        sim=(hh@hh.T)/np.maximum(hn[:,None]*hn[None,:],1e-12); importance=(hn*bn)**2
        paircost=np.minimum(importance[:,None],importance[None,:])*np.maximum(0,1-sim**2)
        ii,jj=np.triu_indices(m,1); order=np.argsort(paircost[ii,jj],kind='stable')[:proposal_budget]
        old=float(np.mean(residual**2)/norm); winner=None
        for q in order:
            i,j=int(ii[q]),int(jj[q]); S=tuple(sorted(groups[i]+groups[j])); result=fit(S,i,j)
            if result is not None and (winner is None or result[0]<winner[0]): winner=(*result,i,j,S)
        if winner is None: raise RuntimeError('No valid merge')
        err,a,out,h,residual,i,j,S=winner
        trace.append(dict(layer=layer,width=m-1,left=','.join(map(str,groups[i])),right=','.join(map(str,groups[j])),parent=','.join(map(str,S)),similarity=sim[i,j],edge_delta=err-old,boundary_nrmse=np.sqrt(err)))
        for lst,new in [(groups,S),(A,a),(B,out),(acts,h)]: lst[i]=new; del lst[j]
    A=np.array(A); return A[:,:-1],A[:,-1],np.array(B).T
def reconstruct(teacher,xd,a,b,method,trace):
    w1,b1=arrays(teacher.l1); w2,b2=arrays(teacher.l2); w3,b3=arrays(teacher.l3); x=xd.numpy()
    if method=='hasse':
        w1,b1,w2=merge_layer(x,w1,b1,w2,a,trace,1); h=np.maximum(x@w1.T+b1,0)
        w2,b2,w3=merge_layer(h,w2,b2,w3,b,trace,2)
    elif method=='prune':
        h=np.maximum(x@w1.T+b1,0); s=np.sqrt(np.mean(h*h,axis=0))*np.linalg.norm(w2,axis=0); i=np.sort(np.argsort(s)[-a:]); w1,b1,w2=w1[i],b1[i],w2[:,i]
        h=np.maximum(x@w1.T+b1,0); z=np.maximum(h@w2.T+b2,0); s=np.sqrt(np.mean(z*z,axis=0))*np.linalg.norm(w3,axis=0); j=np.sort(np.argsort(s)[-b:]); w2,b2,w3=w2[j],b2[j],w3[:,j]
    m=Net(a,b)
    if method!='distill': put(m.l1,w1,b1); put(m.l2,w2,b2); put(m.l3,w3,b3)
    return m
@torch.no_grad()
def assess(m,x,y,xd,yd):
    return (m(x).argmax(1)==y).float().mean().item(),((m(xd)-yd).square().mean()/yd.square().mean()).sqrt().item()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=3); p.add_argument('--modes',nargs='+',default=['hasse','prune','distill','staged_prune']); p.add_argument('--steps',type=int,default=1200); p.add_argument('--train',type=int,default=400); p.add_argument('--dreams',type=int,default=2048); p.add_argument('--output',default='hasse_trained_results.tsv'); args=p.parse_args()
    raw=load_digits(); X=torch.tensor(raw.data/16,dtype=torch.float32); Y=torch.tensor(raw.target); rows=[]; traces=[]
    def write(path,rs):
        with open(path,'w') as f: wr=csv.DictWriter(f,fieldnames=list(rs[0]),delimiter='\t'); wr.writeheader(); wr.writerows(rs)
    for seed in range(args.seeds):
        torch.manual_seed(seed); ii,jj=train_test_split(np.arange(len(X)),train_size=args.train,stratify=raw.target,random_state=seed)
        teacher=train(Net(),X[ii],Y[ii],1000,seed); teacher.eval(); teacher.requires_grad_(False)
        dreams=dream(teacher,args.dreams,seed+100); val=dream(teacher,512,seed+200); yd=teacher(dreams); yv=teacher(val)
        def record(method,a,b,m,elapsed,stage):
            acc,err=assess(m,X[jj],Y[jj],val,yv); row=dict(seed=seed,method=method,width1=a,width2=b,parameters=sum(p.numel() for p in m.parameters()),stage=stage,accuracy=acc,dream_nrmse=err,seconds=elapsed); rows.append(row); print(row,flush=True)
        record('teacher',64,32,teacher,0,'final')
        for a,b in [(24,12),(12,6)]:
            for method in args.modes:
                torch.manual_seed(seed+500); t=time.perf_counter(); trace=[]
                if method=='staged_prune':
                    m=teacher; widths=[(48,24),(36,18),(24,12)] if a==24 else [(48,24),(32,16),(20,10),(12,6)]
                    for aa,bb in widths[:-1]:
                        m=reconstruct(m,dreams[:384],aa,bb,'prune',[])
                        train(m,dreams,yd,args.steps//len(widths),seed+800,True)
                    m=reconstruct(m,dreams[:384],a,b,'prune',[])
                    remaining=args.steps-(len(widths)-1)*(args.steps//len(widths))
                else:
                    m=reconstruct(teacher,dreams[:384],a,b,method,trace); remaining=args.steps
                for r in trace: traces.append(dict(seed=seed,target1=a,target2=b,**r))
                record(method,a,b,m,time.perf_counter()-t,'initial')
                train(m,dreams,yd,remaining,seed+800,True); record(method,a,b,m,time.perf_counter()-t,'final')
                write(args.output,rows)
                if traces: write(str(Path(args.output).with_name(Path(args.output).stem+'_trace.tsv')),traces)
if __name__=='__main__': main()
