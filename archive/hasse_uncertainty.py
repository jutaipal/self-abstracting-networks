#!/usr/bin/env python3
"""Bootstrap uncertainty weighted Hasse merging. Requires hasse_dna_cnn.py and hasse_cnn.py.
Bootstrap models are trained before discarding data; only teacher/dreams used for compression.
All methods have identical teacher, dream sets, fixed widths, and retraining schedules.
"""
import argparse,time,csv
from hasse_dna_cnn import CNN,data,dream,train,torch,F,np,arr,CL,K1,K2
from threadpoolctl import threadpool_limits

def count(m):return sum(p.numel() for p in m.parameters())
def write(path,rows):
 with open(path,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
@torch.no_grad()
def confidence(teachers,x,power):
 p=torch.stack([m(x).softmax(1) for m in teachers]); v=p.var(0,unbiased=False).sum(1)
 return (1+v/v.median().clamp_min(.005)).pow(-power).clamp_min(.05)
@torch.no_grad()
def patches(x,k,seed,conf,n=512):
 p=F.pad(x,(k//2,k//2)).unfold(2,k,1).permute(0,2,1,3).reshape(-1,k*x.shape[1]);g=torch.Generator().manual_seed(seed);ix=torch.randperm(len(p),generator=g)[:n];return arr(p[ix]),arr(conf[ix//x.shape[-1]])
def merge(x,w,b,v,k,weight,trace,layer,budget,seed,method):
 # Multiply both affine design matrix and target by sqrt(weight): ReLU is homogeneous.
 X=np.column_stack([x,np.ones(len(x),dtype=np.float32)])*np.sqrt(weight[:,None]);A=np.column_stack([w,b]);H=np.maximum(X@A.T,0)
 if method=='prune':
  s=np.linalg.norm(H,axis=0)*np.linalg.norm(v,axis=0);i=np.sort(np.argsort(s)[-k:]);return w[i],b[i],v[:,i]
 pinv=np.linalg.pinv(X,rcond=1e-5); groups=[(i,) for i in range(len(b))]; acts=list(H.T.copy()); aa=list(A.copy()); vv=list(v.T.copy()); R=np.zeros((len(X),len(v)),np.float32);scale=max(np.mean((H@v.T)**2),1e-10)
 while len(groups)>k:
  h=np.stack(acts);vnow=np.stack(vv);norms=np.linalg.norm(h,axis=1);imp=(norms*np.linalg.norm(vnow,axis=1))**2;sim=h@h.T/np.maximum(norms[:,None]*norms[None,:],1e-10);ii,jj=np.triu_indices(len(groups),1)
  order=np.argsort(np.minimum(imp[ii],imp[jj])*np.maximum(0,1-sim[ii,jj]**2))[:budget];old=float(np.mean(R*R)/scale);best=None
  for q in order:
   i,j=int(ii[q]),int(jj[q]);S=tuple(sorted(groups[i]+groups[j]));Y=H[:,S]@v[:,S].T;base=R-np.outer(acts[i],vv[i])-np.outer(acts[j],vv[j]);z=acts[i]+acts[j];z=z/max(np.linalg.norm(z),1e-10)
   for _ in range(4):
    z=Y@(Y.T@z);z=z/max(np.linalg.norm(z),1e-10)
   a=pinv@z
   for c in (aa[i],aa[j],a,-a):
    f=np.maximum(X@c,0);d=f@f
    if d<1e-10:continue
    out=f@Y/d;r=base+np.outer(f,out);err=float(np.mean(r*r)/scale)
    if best is None or err<best[0]:best=(err,i,j,S,c,f,out,r)
  if best is None:raise RuntimeError('No valid edge')
  err,i,j,S,c,f,out,R=best;trace.append(dict(layer=layer,width=len(groups)-1,left=','.join(map(str,groups[i])),right=','.join(map(str,groups[j])),parent=','.join(map(str,S)),similarity=float(sim[i,j]),edge_delta=err-old,boundary_nrmse=err**.5))
  for l,new in [(groups,S),(acts,f),(aa,c),(vv,out)]:l[i]=new;del l[j]
 A=np.stack(aa);return A[:,:-1],A[:,-1],np.stack(vv).T

def compress(t,x,a,b,method,trace,seed,conf,budget=8):
 m=CNN(a,b);w1=arr(t.c1.weight).reshape(-1,4*K1);b1=arr(t.c1.bias);w2=arr(t.c2.weight);b2=arr(t.c2.bias);w3=arr(t.fc.weight).reshape(CL,2,-1);b3=arr(t.fc.bias)
 p,q=patches(x,K1,seed,conf);w1,b1,v=merge(p,w1,b1,w2.transpose(0,2,1).reshape(-1,len(b1)),a,q,trace,1,budget,seed,method);w2=v.reshape(len(b2),K2,a).transpose(0,2,1).copy()
 with torch.no_grad():
  m.c1.weight.copy_(torch.from_numpy(w1.reshape(a,4,K1)));m.c1.bias.copy_(torch.from_numpy(b1));h=F.relu(m.c1(x))
 p,q=patches(h,K2,seed+1,conf);w2,b2,v=merge(p,w2.reshape(len(b2),-1),b2,w3.reshape(CL*2,-1),b,q,trace,2,budget,seed+1,method)
 with torch.no_grad():
  m.c2.weight.copy_(torch.from_numpy(w2.reshape(b,a,K2)));m.c2.bias.copy_(torch.from_numpy(b2));m.fc.weight.copy_(torch.from_numpy(v.reshape(CL,2*b)));m.fc.bias.copy_(torch.from_numpy(b3))
 return m

def fit(m,x,y,c,steps,seed):
 g=torch.Generator().manual_seed(seed);opt=torch.optim.Adam(m.parameters(),lr=.004);scale=(y.square().mean(1)*c).mean().clamp_min(.01)
 for _ in range(steps):
  ix=torch.randint(len(x),(64,),generator=g);loss=((m(x[ix])-y[ix]).square().mean(1)*c[ix]).mean()/scale;opt.zero_grad();loss.backward();opt.step()
 return m.eval()
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--noise',type=float,default=.15);p.add_argument('--teacher-steps',type=int,default=650);p.add_argument('--steps',type=int,default=250);p.add_argument('--dreams',type=int,default=192);p.add_argument('--dream-steps',type=int,default=45);p.add_argument('--train-size',type=int,default=1500);p.add_argument('--widths',type=int,nargs='+',default=[16,12,8]);p.add_argument('--powers',type=float,nargs='+',default=[0,1,2]);p.add_argument('--output',default='uncertainty');a=p.parse_args();seed=a.seed
 torch.manual_seed(seed);x,y=data(a.train_size,seed);g=torch.Generator().manual_seed(seed+42);flip=torch.rand(len(y),generator=g)<a.noise;y[flip]=(y[flip]+torch.randint(1,5,(int(flip.sum()),),generator=g))%5
 t0=train(CNN(bn=True),x,y,a.teacher_steps,seed); teachers=[t0]
 for j in range(3):
  torch.manual_seed(seed+1000+j);ix=torch.randint(len(y),(len(y),),generator=g);teachers.append(train(CNN(bn=True),x[ix],y[ix],a.teacher_steps,seed+1000+j))
 del x,y,ix
 d=dream(t0,a.dreams,seed+100,a.dream_steps);val=dream(t0,128,seed+200,a.dream_steps);t=t0.folded().requires_grad_(False)
 with torch.no_grad():yd=t(d);yv=t(val)
 cd={s:confidence(teachers,d,s) for s in a.powers};cv={s:confidence(teachers,val,s) for s in a.powers};del teachers,t0
 xt,yt=data(2000,seed+300,True);xi,yi=data(2000,seed+400,False);n0=count(t);rows=[];traces=[];selected=[]
 @torch.no_grad()
 def assess(m,method,s,width,sec):
  e=(m(val)-yv).square().mean(1);return dict(seed=seed,noise=a.noise,method=method,power=s,width=width,parameters=count(m),relative_size=count(m)/n0,dream_mse=float(e.mean()/yv.square().mean().clamp_min(.01)),weighted_mse=float((e*cv[s]).mean()/(yv.square().mean(1)*cv[s]).mean().clamp_min(.01)),iid_accuracy=float((m(xi).argmax(1)==yi).float().mean()),held_accuracy=float((m(xt).argmax(1)==yt).float().mean()),seconds=sec,mean_conf=float(cd[s].mean()))
 for method in ['hasse','prune']:
  for s in a.powers:
   path=[assess(t,method,s,24,0)];m=t;start=time.perf_counter()
   for width in a.widths:
    trace=[];m=compress(m,d,width,width,method,trace,seed+800,cd[s]);fit(m,d,yd,cd[s],a.steps,seed+900);path.append(assess(m,method,s,width,time.perf_counter()-start));traces.extend(dict(seed=seed,noise=a.noise,method=method,power=s,stage=width,**r) for r in trace)
   rows.extend(path)
   for lam in [0,.1,.3,1,3]:
    best=min(path,key=lambda r:r['weighted_mse']+lam*r['relative_size']);selected.append(dict(**best,lambda_cost=lam))
   write(a.output+'_path.tsv',rows);write(a.output+'_selected.tsv',selected)
   if traces:write(a.output+'_trace.tsv',traces)
   print(seed,a.noise,method,s,[(r['width'],round(r['held_accuracy'],3)) for r in path],flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
