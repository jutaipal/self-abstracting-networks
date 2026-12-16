"""Crossed reporter library pilot: blind motif shards versus CNNs."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np,pandas as pd,torch,itertools,argparse
from scipy import sparse
from torch import nn
from pathlib import Path
P=10; L=80; K=8
G=[('constant',-1,-1)]+[('single',i,i) for i in range(P)]+[(g,i,j) for i,j in itertools.combinations(range(P),2) for g in ('and','or')]
TRUE=[0,1,0,G.index(('single',1,1)),G.index(('single',2,2)),G.index(('and',3,4)),G.index(('or',5,6)),G.index(('and',7,8))]
AMP=np.array([5,4,3,3,3,4,3,4.]); FREQ=np.array([.45,.32,.22,.085,.065,.06,.05,.04]); LENGTH=[8,7,9,8,7,9,8,8]
def gates(a):return np.column_stack([np.ones(len(a)) if g=='constant' else a[:,i] if g=='single' else a[:,i]*a[:,j] if g=='and' else np.maximum(a[:,i],a[:,j]) for g,i,j in G]).astype('f')
def rc(m):return 3-m[::-1]
def similarity(a,b):return max(sum(a[i]==q[i+d] for i in range(len(a)) if 0<=i+d<len(q)) for q in (b,rc(b)) for d in range(-len(a)+5,len(b)-4))/max(len(a),len(b))
def setup(seed):
 r=np.random.default_rng(seed);ms=[]
 for k in LENGTH:
  while True:
   m=r.integers(4,size=k,dtype=np.int8)
   if len(set(m))>=3 and all(similarity(m,b)<.70 for b in ms):break
  ms.append(m)
 a=np.zeros((10,P));a[:,0]=1
 for j,types in {1:[0,1],2:[2,3],3:[4,5,6],4:[4,5,7],5:[6,7],6:[8,9],7:[0,8,9],8:[1,8,9],9:[2,5,7]}.items():a[types,j]=1
 return ms,a
def contexts(r,a,novel=False):
 a=a.copy()
 if novel:
  for j in range(1,P):a[:,j]=a[r.permutation(len(a)),j]
 return (np.repeat(a,3,0)*r.uniform(.65,1.35,(len(a)*3,P))).astype('f')
def background(r,n):
 gc=r.uniform(.32,.68,n);u=r.random((n,L));return np.where(u<(1-gc[:,None])/2,0,np.where(u<.5,1,np.where(u<.5+gc[:,None]/2,2,3))).astype(np.int8)
def insert(r,s,m,rate=.10):
 m=m.copy();mut=r.random(len(m))<rate;m[mut]=(m[mut]+r.integers(1,4,mut.sum()))%4
 if r.random()<.5:m=rc(m)
 p=r.integers(L-len(m)+1);s[p:p+len(m)]=m
def affinity(s,m):
 w=np.lib.stride_tricks.sliding_window_view(s,len(m),axis=1);d=np.minimum((w!=m).sum(2),(w!=rc(m)).sum(2)).min(1);return np.where(d<=2,np.exp(-.85*d),0).astype('f')
def features(s,ms):return np.column_stack([affinity(s,m) for m in ms])
def signal(s,a,ms):return (features(s,ms)*AMP)@gates(a)[:,TRUE].T
def data(r,n,a,ms):
 s=background(r,n)
 for i,j in zip(*np.where(r.random((n,K))<FREQ)):insert(r,s[i],ms[j])
 f=signal(s,a,ms);gc=np.isin(s,[1,2]).mean(1);bias=3*(gc-.5)+4*(gc-.5)**2;y=f+bias[:,None]+r.normal(0,.7,(n,1))+r.normal(0,1.3,(n,len(a)))
 return s,y.astype('f'),f.astype('f')
def rc_code(k):
 z=np.arange(4**k);r=np.zeros_like(z);v=z.copy()
 for _ in range(k):r=4*r+3-v%4;v//=4
 return r
def words(s,k):
 n,l=s.shape;z=np.zeros((n,l-k+1),int)
 for j in range(k):z=4*z+s[:,j:j+l-k+1]
 z=np.minimum(z,rc_code(k)[z]);x=sparse.csr_matrix((np.ones(z.size,'f'),(np.repeat(np.arange(n),z.shape[1]),z.ravel())),shape=(n,4**k));x.data[:]=1;return x.tocsc()
def decode(x,k):return np.array([(x//4**j)%4 for j in range(k-1,-1,-1)],np.int8)
def score(x,p):
 n=x.shape[0];c=np.asarray(x.sum(0)).ravel();ss=c*(1-c/n);v=(x.T@p)/np.sqrt(np.maximum(ss[:,None],1));v[c<4]=0;return v
def propose(s,y,a,method,budget=28):
 h=gates(a);v=h-h.mean(0);v[:,0]=1;p=(y-y.mean(0))@v/np.sqrt(np.maximum((v*v).sum(0),1e-8));cache={k:words(s,k) for k in range(5,10)};rcs={k:rc_code(k) for k in cache};sc=score(cache[5],p);pool=[]
 if method=='global':
  for k in range(6,10):
   z=score(cache[k],p);rank=np.max(abs(z),1);ix=np.argsort(-rank)[:budget*4];pool.extend((float(rank[i]),decode(i,k)) for i in ix)
  pool.sort(key=lambda x:-x[0])
 else:
  for j in range(p.shape[1]):
   if np.std(p[:,j])<1e-6:continue
   q=np.argsort(-abs(sc[:,j]))[:4].tolist();cj=[]
   for k in range(6,10):
    c=sorted({min(v,int(rcs[k][v])) for x in q for u in (x,int(rcs[k-1][x])) for b in range(4) for v in (u*4+b,b*4**(k-1)+u)})
    z=score(cache[k][:,c],p[:,j:j+1])[:,0];ii=np.argsort(-abs(z))[:4];q=[c[i] for i in ii]
    if k>=7:cj.extend((float(abs(z[i])),decode(c[i],k)) for i in ii)
   cj.sort(key=lambda x:-x[0]);pool.extend((rank,val,m) for rank,(val,m) in enumerate(cj[:4]))
  pool.sort(key=lambda x:(x[0],-x[1]));pool=[(v,m) for _,v,m in pool]
 out=[]
 for _,m in pool:
  if all(similarity(m,q)<.75 for q in out):out.append(m)
  if len(out)==budget:break
 return out
def fit_joint(f,g,y,fv,gv,yv):
 F=np.column_stack([np.ones(len(f)),f]);V=np.column_stack([np.ones(len(fv)),fv]);m=F.shape[1];h=g.shape[1];gf=F.T@F;gg=g.T@g;rhs=(F.T@y@g).ravel();diag=(np.diag(gf)[:,None]*np.diag(gg)).ravel();sel=[0];best=None
 for step in range(40):
  i,j=np.divmod(sel,h);gr=(gf[:,i][:,None,:]*gg[:,j][None,:,:]).reshape(m*h,-1);mat=gr[sel];w=np.linalg.lstsq(mat,rhs[sel],rcond=1e-8)[0];pred=(V[:,i]*w)@gv[:,j].T;err=np.mean((yv-pred)**2)
  if best is None or err<best[0]-1e-6:best=(err,np.array(sel),w.copy())
  r=rhs-gr@w;inv=np.linalg.pinv(mat,rcond=1e-8);den=diag-((gr@inv)*gr).sum(1);gain=np.divide(r*r,den,out=np.full(len(r),-np.inf),where=den>1e-5);gain[sel]=-np.inf;gain[1:h]=-np.inf
  z=int(np.argmax(gain))
  if not np.isfinite(gain[z]):break
  sel.append(z)
 _,sel,w=best;i,j=np.divmod(sel,h);return i,j,w
def predict(s,a,ms,model):
 f=np.column_stack([np.ones(len(s)),features(s,ms)]);i,j,w=model;return (f[:,i]*w)@gates(a)[:,j].T
class CNN(nn.Module):
 def __init__(self,context=True):
  super().__init__();self.context=context;self.conv=nn.Sequential(nn.Conv1d(4,32,9,padding=4),nn.ReLU(),nn.Conv1d(32,48,5,padding=2),nn.ReLU());self.head=nn.Sequential(nn.Linear(96+(P if context else 0),64),nn.ReLU(),nn.Linear(64,1))
 def forward(self,x,a):
  z=self.conv(torch.cat([x,x.flip([1,2])],0));z=torch.cat([z.amax(2),z.mean(2)],1);u,v=z.chunk(2);z=(u+v)/2
  if self.context:
   z=torch.cat([z[:,None,:].expand(-1,len(a),-1),a[None,:,:].expand(len(z),-1,-1)],2);return self.head(z).squeeze(-1)
  return self.head(z).expand(-1,len(a))
def onehot(s):return torch.nn.functional.one_hot(torch.from_numpy(s.astype('int64')),4).permute(0,2,1).float()
def cnn_fit(s,a,y,sv,av,yv,seed,context,epochs):
 torch.manual_seed(seed);torch.set_num_threads(2);net=CNN(context);opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=1e-4);x=onehot(s);v=onehot(sv);a=torch.tensor(a);av=torch.tensor(av);y=torch.tensor(y);yv=torch.tensor(yv);best=None
 for ep in range(epochs):
  net.train()
  for ix in torch.randperm(len(x)).split(128):
   opt.zero_grad();loss=(net(x[ix],a)-y[ix]).square().mean();loss.backward();opt.step()
  net.eval()
  with torch.no_grad():loss=torch.cat([(net(vv,av)-yy).square().flatten() for vv,yy in zip(v.split(256),yv.split(256))]).mean().item()
  if best is None or loss<best[0]:best=(loss,{k:v.detach().clone() for k,v in net.state_dict().items()})
 net.load_state_dict(best[1]);net.eval()
 def pr(s,a):
  with torch.no_grad():return torch.cat([net(z,torch.tensor(a)) for z in onehot(s).split(256)]).numpy()
 return pr
def trial(seed,n,epochs):
 r=np.random.default_rng(seed);ms,types=setup(seed);a,av,at=[contexts(r,types) for _ in range(3)];an=contexts(r,types,True);s,y,f=data(r,n,a,ms);sv,yv,fv=data(r,n//2,av,ms);st,yt,ft=data(r,n//2,at,ms);sn,yn,fn=data(r,n//2,an,ms)
 b=background(r,100);bs=[]
 for m in ms:
  q=b.copy()
  for z in q:insert(r,z,m,rate=.08)
  bs.append(q)
 ab=np.concatenate([an,np.ones((5,P),'f'),np.zeros((5,P),'f')]);truth=np.stack([signal(q,ab,ms)-signal(b,ab,ms) for q in bs]);models={};meta={}
 for method in ('global','shard','oracle'):
  cand=ms if method=='oracle' else propose(s,y,a,method);F=features(s,cand);V=features(sv,cand);model=fit_joint(F,gates(a),y,V,gates(av),yv);models[method]=lambda ss,aa,cand=cand,model=model:predict(ss,aa,cand,model)
  selected=set(model[0])-{0};meta[method]=[max([similarity(m,cand[i-1]) for i in selected],default=0) for m in ms];print(seed,method,len(cand),len(selected),np.round(meta[method],2),flush=True)
 for name,context in [('CNN_sequence',False),('CNN_context',True)]:models[name]=cnn_fit(s,a,y,sv,av,yv,seed,context,epochs);print(seed,name,'trained',flush=True)
 out=[];detail=[]
 for name,pr in models.items():
  pt=pr(st,at);pn=pr(sn,an);base=pr(b,ab);delta=np.stack([pr(q,ab)-base for q in bs]);ratio=np.sum((delta-truth)**2,axis=(1,2))/np.maximum(np.sum(truth**2,axis=(1,2)),1e-9)
  out.append(dict(seed=seed,method=name,test_mse=np.mean((pt-yt)**2),novel_mse=np.mean((pn-yn)**2),signal_mse=np.mean((pn-fn)**2),common_delta_nrmse=np.sqrt(ratio[:3]).mean(),rare_delta_nrmse=np.sqrt(ratio[3:]).mean(),rare_recovered=np.sum(ratio[3:]<.25),common_recovered=np.sum(ratio[:3]<.25),motif_recovered=np.sum(np.array(meta[name])>=.75) if name in meta else np.nan))
  for j in range(K):detail.append(dict(seed=seed,method=name,motif=j,gate=G[TRUE[j]][0],freq=FREQ[j],delta_nrmse=np.sqrt(ratio[j]),similarity=meta[name][j] if name in meta else np.nan))
 print(pd.DataFrame(out).round(3).to_string(index=False),flush=True);return out,detail
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=3);p.add_argument('--n',type=int,default=1800);p.add_argument('--epochs',type=int,default=20);p.add_argument('--out',default=str(Path(__file__).with_name('runs.tsv')));args=p.parse_args();rows=[];details=[]
 for i in range(args.reps):
  r,d=trial(20261218+i,args.n,args.epochs);rows+=r;details+=d;pd.DataFrame(rows).to_csv(args.out,sep='\t',index=False);pd.DataFrame(details).to_csv(Path(args.out).with_name('detail.tsv'),sep='\t',index=False)
 print(pd.DataFrame(rows).groupby('method').mean(numeric_only=True).round(3).to_string())
