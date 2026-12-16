"""OR across alternative sequence-context branches, not within a TF pair."""
from realistic_motif import *
import realistic_motif as rm
from scipy.optimize import minimize
PAIRS=list(itertools.combinations(range(P),2)); CG=[()]+[(i,) for i in range(P)]+PAIRS
freq=np.array([.42,.3,.22,.14,.10,.075,.055,.04]); amp=np.array([4,3,2.5,4,4,4,4,4])
def gate(a):return np.column_stack([np.ones(len(a)),a,*[np.sqrt(a[:,i]*a[:,j]) for i,j in PAIRS]]).astype('f')
rm.gates=gate

def ctx(r,pairs,n,mix):
 a=np.zeros((n,P),'f')
 for i in range(n):
  j=r.choice(5,p=[.4,.25,.15,.12,.08]);active=[j] if r.random()>.12 else []
  if r.random()<mix:active.append(r.choice([k for k in range(5) if k!=j]))
  for k in active:a[i,pairs[k]]=r.uniform(.6,1.4,2)
  for k in range(5):
   if not a[i,pairs[k]].any() and r.random()<.35:a[i,r.choice(pairs[k])]=r.uniform(.6,1.4)
 return a

def signal2(s,a,m,idx):
 f=features(s,m)*amp;return f[:,:3].sum(1)[:,None]+(f[:,3:,None]*gate(a)[:,idx].T[None,:,:]).max(1)
def dat(r,n,a,m,idx):
 s=background(r,n)
 for i,j in zip(*np.where(r.random((n,8))<freq)):insert(r,s[i],m[j])
 f=signal2(s,a,m,idx);return s,(f+2*(np.isin(s,[1,2]).mean(1)-.5)[:,None]+r.normal(0,.5,(n,1))+r.normal(0,1,(n,len(a)))).astype('f'),f

def discover(s,y,a,sv,yv,av):
 ms=propose(s,y,a,'shard',budget=20)
 for m in propose(s,y,a,'global',budget=20):
  if all(similarity(m,q)<.75 for q in ms):ms.append(m)
  if len(ms)>=28:break
 i,j,w=fit_joint(features(s,ms),gate(a),y,features(sv,ms),gate(av),yv);keep={}
 for ii,jj,ww in zip(i,j,w):
  if ii>0 and ww>0 and (ii not in keep or ww>keep[ii][1]):keep[ii]=(jj,ww)
 return [ms[ii-1] for ii in keep],np.array([v[0] for v in keep.values()],int)

def fit(s,y,a,ms,js,mode):
 common=js==0;gc=np.isin(s,[1,2]).mean(1)-.5
 def comp(s,a):return features(s,ms)[:,:,None]*gate(a)[:,js].T[None,:,:]
 def pred(w,z,gc):
  v=(z[:,common,:]*w[:len(ms)][None,common,None]).sum(1)+w[-2]+w[-1]*gc[:,None];u=z[:,~common,:]*w[:len(ms)][None,~common,None]
  if u.shape[1]:v=v+(u.max(1) if mode=='max' else u.sum(1))
  return v,u
 z=comp(s,a)
 def fun(w):
  pr,u=pred(w,z,gc);r=pr-y;grad=np.empty(len(w));grad[:len(ms)][common]=2*np.einsum('nc,nkc->k',r,z[:,common,:])/r.size
  v=z[:,~common,:]
  if mode=='max' and u.shape[1]:v=v*(np.arange(u.shape[1])[None,:,None]==u.argmax(1)[:,None,:])
  grad[:len(ms)][~common]=2*np.einsum('nc,nkc->k',r,v)/r.size;grad[-2]=2*r.mean();grad[-1]=2*np.mean(r*gc[:,None]);return np.mean(r*r),grad
 w=minimize(fun,np.r_[np.ones(len(ms))*2,0.,0.],jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(ms)+[(None,None)]*2,options={'maxiter':100,'ftol':1e-10}).x
 return lambda ss,aa:pred(w,comp(ss,aa),np.isin(ss,[1,2]).mean(1)-.5)[0]

def intervention(r,m,idx,pairs,pr):
 e=t=0.
 for i,j in itertools.combinations(range(5),2):
  b=background(r,40);u=b.copy();v=b.copy();w=b.copy();u[:,10:10+len(m[i+3])]=m[i+3];v[:,40:40+len(m[j+3])]=m[j+3];w=u.copy();w[:,40:40+len(m[j+3])]=m[j+3];a=np.zeros((4,P),'f');a[1,pairs[i]]=1;a[2,pairs[j]]=1;a[3,pairs[i]]=1;a[3,pairs[j]]=1
  tr=signal2(w,a,m,idx)-signal2(u,a,m,idx)-signal2(v,a,m,idx)+signal2(b,a,m,idx);z=pr(w,a)-pr(u,a)-pr(v,a)+pr(b,a);e+=np.sum((z-tr)**2);t+=np.sum(tr**2)
 return np.sqrt(e/t)

def trial(seed,mix,n,epochs):
 r=np.random.default_rng(seed);m,_=setup(seed);pairs=np.random.default_rng(seed+3).permutation(P).reshape(5,2);idx=[CG.index(tuple(sorted(p))) for p in pairs];a=ctx(r,pairs,100,mix);av=ctx(r,pairs,40,mix);at=ctx(r,pairs,80,mix);an=ctx(r,pairs,80,.8);s,y,_=dat(r,n,a,m,idx);sv,yv,_=dat(r,n//2,av,m,idx);st,yt,ft=dat(r,n//2,at,m,idx);sn,yn,fn=dat(r,n//2,an,m,idx)
 ms,js=discover(s,y,a,sv,yv,av);print('selected',seed,mix,len(ms),[(CG[j],round(max(similarity(mm,q) for q in m),2)) for mm,j in zip(ms,js)],flush=True)
 models={name:fit(s,y,a,ms,js,name) for name in ['sum','max']};models['known_max']=fit(s,y,a,m,np.array([0,0,0,*idx]),'max');models['known_sum']=fit(s,y,a,m,np.array([0,0,0,*idx]),'sum')
 if epochs:models['CNN']=cnn_fit(s,a,y,sv,av,yv,seed,True,epochs)
 b=background(r,80);aa=np.zeros((6,P),'f')
 for i in range(5):aa[i+1,pairs[i]]=1
 bs=[]
 for q in m:
  z=b.copy();z[:,20:20+len(q)]=q;bs.append(z)
 tr=np.stack([signal2(z,aa,m,idx)-signal2(b,aa,m,idx) for z in bs]);rows=[]
 for name,pr in models.items():
  d=np.stack([pr(z,aa)-pr(b,aa) for z in bs]);err=np.sqrt(((d-tr)**2).sum((1,2))/np.maximum((tr**2).sum((1,2)),1e-8));rows.append(dict(seed=seed,mix=mix,method=name,validation_mse=np.mean((pr(sv,av)-yv)**2),iid_mse=np.mean((pr(st,at)-yt)**2),novel_mse=np.mean((pr(sn,an)-yn)**2),novel_signal_mse=np.mean((pr(sn,an)-fn)**2),common=int(sum(err[:3]<.5)),rare=int(sum(err[3:]<.5)),rare_nrmse=err[3:].mean(),or_nrmse=intervention(np.random.default_rng(seed+99),m,idx,pairs,pr)))
 print(pd.DataFrame(rows).round(3).to_string(index=False),flush=True);return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=3);p.add_argument('--n',type=int,default=1500);p.add_argument('--epochs',type=int,default=0);p.add_argument('--out',default='context_or_runs.tsv');args=p.parse_args();rows=[]
 for mix in [0.,.15]:
  for seed in range(20261230,20261230+args.reps):
   rows+=trial(seed,mix,args.n,args.epochs);pd.DataFrame(rows).to_csv(args.out,sep='\t',index=False)
 print(pd.DataFrame(rows).groupby(['mix','method']).mean(numeric_only=True).round(3).to_string())
