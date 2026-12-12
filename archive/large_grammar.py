import numpy as np, time, csv
from scipy.special import expit
from sklearn.linear_model import Ridge
# Three 6bp sites, each with 64 variants; unknown pairwise low rank interaction.
def run(seed):
 r=np.random.default_rng(seed); t=time.perf_counter(); k=64; d=3
 seq=r.integers(0,4,(3,k,6)); pwm=r.normal(size=(3,6,4)); a=np.array([pwm[i,np.arange(6),seq[i]].sum(1) for i in range(3)]); a=expit(a/2)
 # Binding occupancy plus cooperative interactions, with distance-dependent term.
 Y=a[0,:,None,None]+a[1,None,:,None]+a[2,None,None,:]+3*a[0,:,None,None]*a[1,None,:,None]+2*a[1,None,:,None]*a[2,None,None,:]+4*a[0,:,None,None]*a[1,None,:,None]*a[2,None,None,:]
 ids=r.choice(k**3,12000,replace=False); train=np.array(np.unravel_index(ids,Y.shape)).T; y=Y.ravel()[ids]; testids=np.setdiff1d(np.arange(k**3),ids); test=np.array(np.unravel_index(testids,Y.shape)).T; yt=Y.ravel()[testids]; scale=yt.std()
 # particular graph: table of memorised triples; unsupported default mean
 # Lift: empirical conditional means per site, from disjoint half of memory.
 # Collapse: orthogonal polynomial interaction basis on inferred site scores.
 def features(x, scores):
  z=np.stack([scores[i,x[:,i]] for i in range(3)],1); A,B,C=z.T
  return np.stack([A,B,C,A*B,A*C,B*C,A*B*C],1)
 scores=np.zeros((3,k)); half=len(y)//2
 for i in range(3):
  scores[i]=np.bincount(train[:half,i],weights=y[:half],minlength=k)/np.bincount(train[:half,i],minlength=k)
 # alternating least squares in multilinear tensor with rank two per axis (constant plus latent)
 def fit(order):
  s=scores.copy(); s=(s-s.mean(1,keepdims=True))/s.std(1,keepdims=True)
  for it in range(40):
   model=Ridge(alpha=1e-9).fit(features(train,s)[:,:order],y)
   for i in range(3):
    zero=s.copy(); zero[i]=0; one=zero.copy(); one[i]=1
    base=model.predict(features(train,zero)[:,:order]); slope=model.predict(features(train,one)[:,:order])-base
    s[i]=np.bincount(train[:,i],weights=slope*(y-base),minlength=k)/(np.bincount(train[:,i],weights=slope*slope,minlength=k)+1e-12)
    s[i]=(s[i]-s[i].mean())/(s[i].std()+1e-12)
  model=Ridge(alpha=1e-9).fit(features(train,s)[:,:order],y)
  return np.sqrt(np.mean((model.predict(features(test,s)[:,:order])-yt)**2))/scale, np.sqrt(np.mean((model.predict(features(train,s)[:,:order])-y)**2))/scale
 # additive one-hot baseline
 X=np.eye(k)[train].reshape(len(train),-1); Xt=np.eye(k)[test].reshape(len(test),-1); m=Ridge(alpha=1e-6).fit(X,y); additive=np.sqrt(np.mean((m.predict(Xt)-yt)**2))/scale; del X,Xt
 err, tr=fit(7)
 return [seed,np.sqrt(np.mean((yt-y.mean())**2))/scale,additive,err,tr,time.perf_counter()-t]
if __name__=='__main__':
 with open('/mnt/data/large_grammar.tsv','w') as f:
  w=csv.writer(f,delimiter='\t'); w.writerow(['seed','memory_nrmse','additive_nrmse','factor_nrmse','replay_nrmse','seconds']);
  for seed in range(5):
   row=run(seed); print(row,flush=True); w.writerow(row); f.flush()
