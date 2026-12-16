"""Exact empirical quadratic-network fitting from compressed second/fourth moments.
No learned directions or individual examples retained by memory fit.
"""
from experiment import *
I,K=np.triu_indices(D); Q=len(I); MULT=np.where(I==K,1.,2.); DIAG=(I==K).astype(float)
quad=np.stack([I,K],axis=1); quadruple=np.sort(np.concatenate([np.broadcast_to(quad[:,None,:],(Q,Q,2)),np.broadcast_to(quad[None,:,:],(Q,Q,2))],axis=2),axis=2).reshape(-1,4)
_,FIRST,MAP=np.unique(quadruple,axis=0,return_index=True,return_inverse=True);MAP=MAP.reshape(Q,Q)

def memory(data):
 x,g,y=data;out=[]
 for j in range(J):
  a=x[g==j];b=y[g==j];f=a[:,I]*a[:,K];out.append((len(a),f.sum(0),(f.T@f).ravel()[FIRST],f.T@b,b.sum(),b@b))
 return out

def restore(m):
 n,s,q,h,sy,yy=m
 gram=(q[MAP]-s[:,None]*DIAG[None,:]-DIAG[:,None]*s[None,:]+n*DIAG[:,None]*DIAG[None,:])*MULT[:,None]*MULT[None,:]
 return n,gram,(h-sy*DIAG)*MULT,yy

def rawstats(data):
 x,g,y=data;out=[]
 for j in range(J):
  a=x[g==j];b=y[g==j];f=(a[:,I]*a[:,K]-DIAG)*MULT;out.append((len(a),f.T@f,f.T@b,b@b))
 return out

def loss(B,s):
 n,G,h,yy=s;v=B[I,K];return (yy-2*h@v+v@G@v)/n

def fit(s,sv,sign,init):
 if len(sign)==0:return np.zeros((D,D))
 n,G,h,yy=s;sign=np.array(sign);init=np.asarray(init);best=[float('inf'),init.copy()]
 def mat(z):
  W=z.reshape(-1,D);return (W.T*sign)@W
 def fun(z):
  W=z.reshape(-1,D);B=mat(z);v=B[I,K];dv=2*(G@v-h)/n;dB=np.zeros((D,D));dB[I,K]=dv/MULT;dB[K,I]=dv/MULT
  return (yy-2*h@v+v@G@v)/n,(2*sign[:,None]*(W@dB)).ravel()
 def cb(z):
  v=loss(mat(z),sv)
  if v<best[0]:best[:]=[v,z.copy()]
 cb(init.ravel());minimize(fun,init.ravel(),jac=True,method='L-BFGS-B',callback=cb,options={'maxiter':120,'ftol':1e-12});return mat(best[1])

def trial2(seed,n=6000):
 r=np.random.default_rng(seed);T=np.zeros((J,D,D))
 for j in range(J):
  U=np.linalg.qr(r.normal(size=(D,2)))[0];T[j]=1.4*np.outer(U[:,0],U[:,0])
  if j==0:T[j]-=1.1*np.outer(U[:,1],U[:,1])
 tr,va,te=[sample(r,k,T) for k in (n,n,12000)];mt,mv=memory(tr),memory(va);st,sv=rawstats(tr),rawstats(va);rt,rv=list(map(restore,mt)),list(map(restore,mv))
 for a,b in zip(st+sv,rt+rv):
  for u,v in zip(a,b):np.testing.assert_allclose(u,v,rtol=1e-9,atol=1e-9)
 init=r.normal(0,.08,(J,2,D));raw=np.array([fit(a,b,[1,-1],w) for a,b,w in zip(st,sv,init)])
 # No training rows, raw-derived Gram matrices or raw model used during memory optimization.
 del tr,va,st,sv
 exact=np.array([fit(a,b,[1,-1],w) for a,b,w in zip(rt,rv,init)])
 # Rank adaptation: select per gate on independent memory validation; zero, positive, negative, or signed pair.
 selected=[];ranks=[]
 for j,(a,b) in enumerate(zip(rt,rv)):
  _,s,_,h,sy,_=mt[j];H=np.zeros((D,D));H[I,K]=(h-sy*s/a[0])/(2*a[0]);H[K,I]=H[I,K];e,U=np.linalg.eigh(H);w=np.stack([U[:,-1]*np.sqrt(max(e[-1],1e-5)),U[:,0]*np.sqrt(max(-e[0],1e-5))]);choices=[np.zeros((D,D)),fit(a,b,[1],w[:1]),fit(a,b,[-1],w[1:]),fit(a,b,[1,-1],w)];i=np.argmin([loss(z,b) for z in choices]);selected.append(choices[i]);ranks.append([0,1,1,2][i])
 out=[]
 for name,B in [('raw_neural',raw),('exact_memory_neural',exact),('memory_rank_adapt',np.array(selected))]:
  rec=[]
  for j in range(J):
   e,u=np.linalg.eigh(B[j]);et,ut=np.linalg.eigh(T[j]);rec.append(float((u[:,-1]@ut[:,-1])**2) if e[-1]>.1 else 0.)
  out.append(dict(seed=seed,method=name,excess=risk(B,T),test_mse=val(B,te),rare_recovered=sum(z>.8 for z in rec[1:]),rank=sum(ranks) if name=='memory_rank_adapt' else 2*J,raw_matrix_maxdiff=np.max(abs(B-raw))))
 return out
if __name__=='__main__':
 rows=[]
 for i in range(8):
  rows+=trial2(35100+i);pd.DataFrame(rows).to_csv(Path(__file__).with_name('moment_runs.tsv'),sep='\t',index=False);print(i,flush=True)
 s=pd.DataFrame(rows).groupby('method').mean(numeric_only=True).drop(columns='seed');s.to_csv(Path(__file__).with_name('moment_summary.tsv'),sep='\t');print(s.round(5));print('moments',len(FIRST),'payload bytes',2*J*(len(FIRST)+2*Q+3)*8)
