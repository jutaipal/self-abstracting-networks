"""Fresh MR004 main-effect mechanism recovery, noise and CPU cost pilot."""
import retest as m
import numpy as np, torch, time, json, sys, copy
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from pathlib import Path

def tensor(x):return F.one_hot(torch.from_numpy(x.astype(np.int64)),4).permute(0,2,1).float().contiguous()
class Net(nn.Module):
 def __init__(self,weights=None):
  super().__init__();self.conv=nn.Conv1d(4,96,9);self.head=nn.Linear(96,2)
  with torch.no_grad():
   self.conv.bias.fill_(-1.)
   if weights is not None:self.conv.weight.copy_(weights);self.conv.bias.fill_(4.5)
 def features(self,x):
  w,b=self.conv.weight,self.conv.bias
  return torch.sigmoid(torch.maximum(F.conv1d(x,w,b).amax(-1),F.conv1d(x,w.flip((1,2)),b).amax(-1)))
 def forward(self,x,c):return self.head(self.features(x)).gather(1,c[:,None]).squeeze(1)

def run(seed=42006):
 r,pwm,p,beta,gate,pairs,gamma=m.construct(seed);gamma[:]=0
 lo=np.log2(np.maximum(pwm,1e-5)/.25);f=torch.tensor(lo-lo.max(1,keepdims=True),dtype=torch.float32)
 x,c=m.gen(r,9500,pwm,p,pairs);truth=m.truth(m.af(x,f),c,beta,gate,pairs,gamma);y=truth+r.normal(0,2,len(x))
 ab,c1,_=m.pairs_test(r,pwm,p,pairs);a,b=ab[:2];td=m.truth(m.af(b,f),c1,beta,gate,pairs,gamma)-m.truth(m.af(a,f),c1,beta,gate,pairs,gamma)
 X=tensor(x);C=torch.tensor(c,dtype=torch.long);Y=torch.tensor(y,dtype=torch.float32)
 start=time.perf_counter();S=m.matrix(x).tocsc();exact=m.grow(S[:4500],y[:4500],c[:4500],'exact');disc=time.perf_counter()-start
 weights=torch.full((96,4,9),-4.5)
 for i,g in enumerate(exact):weights[i,torch.tensor((g[0]//m.POW)%4),torch.arange(9)]=0
 results=[];curves={};out=Path(f'cnn_pwm_{seed}.json')
 def save():out.write_text(json.dumps(dict(seed=seed,discovery_seconds=disc,exact_bank=[[m.word(k) for k in g] for g in exact],curves=curves,results=results),indent=2))
 def metrics(name,pred,delta,elapsed,params,infer,extra=None):
  rows=[]
  for j in range(m.M):
   for k in (0,1):
    ix=(np.arange(len(td))//32==j)&(c1==k);u,v=td[ix],delta[ix];active=bool(beta[j] and gate[j] in (0,k+1));rat=float(v.mean()/u.mean()) if abs(u.mean())>1e-8 else None
    rows.append(dict(rank=j+1,context=k,active=active,beta=float(beta[j]),ratio=rat,skill=float(1-np.mean((u-v)**2)/max(np.mean(u*u),1e-6)),mse=float(np.mean((u-v)**2)),recovered=bool(active and rat is not None and .5<=rat<=1.5)))
  bins=[]
  for j in range(4):
   z=[q for q in rows if q['active'] and 24*j<q['rank']<=24*(j+1)];bins.append(dict(n=len(z),recovered=sum(q['recovered'] for q in z),skill=float(np.mean([q['skill'] for q in z]))))
  parts={}
  for key,sl in [('train',slice(0,6000)),('validation',slice(6000,7500)),('test',slice(7500,None))]:
   d=pred[sl]-truth[sl];e=y[sl]-truth[sl];parts[key]=dict(excess=float(np.mean(d*d)),noisy=float(np.mean((pred[sl]-y[sl])**2)),noise_tracking=float(np.mean(d*e)))
  xx=x[7500:7756];cc=c[7500:7756]
  for _ in range(2):infer(xx,cc)
  times=[]
  for _ in range(7):
   st=time.perf_counter();infer(xx,cc);times.append(time.perf_counter()-st)
  q=dict(method=name,seconds=elapsed,parameters=params,inference_ms=1000*float(np.median(times)),splits=parts,bins=bins,null_mse=float(np.mean([q['mse'] for q in rows if not q['beta']])),rows=rows,extra=extra)
  results.append(q);save();print(name,parts,bins,'seconds',elapsed,'inference_ms',q['inference_ms'],flush=True)
 def ridge(name,feature,elapsed,params):
  st=time.perf_counter();A=m.design(feature(x),c);models=[Ridge(alpha=l).fit(A[:6000],y[:6000]) for l in (1,5,20,80)];model=min(models,key=lambda z:np.mean((z.predict(A[6000:7500])-y[6000:7500])**2));elapsed+=time.perf_counter()-st
  infer=lambda z,cc:model.predict(m.design(feature(z),cc))
  metrics(name,model.predict(A),infer(b,c1)-infer(a,c1),elapsed,params,infer,dict(alpha=model.alpha))
 def frozen(z):
  with torch.no_grad():return torch.cat([torch.sigmoid(torch.maximum(F.conv1d(q,weights).amax(-1),F.conv1d(q,weights.flip((1,2))).amax(-1))+4.5) for q in tensor(z).split(256)]).numpy()
 ridge('frozen_seed_affinity',frozen,disc,96*36+96+193+1)
 st=time.perf_counter();pool=m.grow(S[:4500],y[:4500],c[:4500],'supported');pooltime=time.perf_counter()-st
 # Count scan time separately for pooled method, not the unrelated exact-bank search.
 st=time.perf_counter();m.matrix(x).tocsc();pooltime+=time.perf_counter()-st
 ridge('supported_pooling',lambda z:m.feats(m.matrix(z).tocsc(),pool),pooltime,194)
 ridge('oracle_pwm',lambda z:m.af(z,f),0,96*36+194)
 for name,init in [('random_cnn',None),('seeded_cnn',weights)]:
  torch.manual_seed(seed);net=Net(init);opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01);gen=torch.Generator().manual_seed(seed);best=None;trace=[];st=time.perf_counter()
  def predict(z,cc):
   with torch.no_grad():return torch.cat([net(v,w) for v,w in zip(z.split(256),cc.split(256))]).numpy()
  for epoch in range(1,25):
   net.train()
   for idx in torch.randperm(6000,generator=gen).split(128):
    opt.zero_grad();loss=F.mse_loss(net(X[idx],C[idx]),Y[idx]);loss.backward();opt.step()
   net.eval();pv=predict(X[6000:7500],C[6000:7500]);val=float(np.mean((pv-y[6000:7500])**2));elapsed=time.perf_counter()-st+(disc if init is not None else 0)
   if best is None or val<best[0]:best=(val,epoch,copy.deepcopy(net.state_dict()))
   trace.append(dict(epoch=epoch,val=val,seconds=elapsed))
   if epoch in (6,12,24):print(name,epoch,val,elapsed,flush=True)
   curves[name]=trace;save()
  elapsed=time.perf_counter()-st+(disc if init is not None else 0);net.load_state_dict(best[2]);net.eval()
  infer=lambda z,cc:predict(tensor(z),torch.tensor(cc,dtype=torch.long))
  metrics(name,predict(X,C),infer(b,c1)-infer(a,c1),elapsed,sum(p.numel() for p in net.parameters()),infer,dict(best_epoch=best[1],best_val=best[0]))
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 42006)
