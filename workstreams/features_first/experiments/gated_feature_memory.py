"""Sequential gated linear experts; known gates isolate learning/forgetting, not discovery."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
P=48; B=44; N=512; beta=1.3/(np.arange(P)+1)**.13
# Four common rules plus two rare rules active in each episode, each rare rule revisited once.
def batches(seed):
 rng=np.random.default_rng(seed); perm=rng.permutation(np.arange(4,P)).reshape(-1,2)
 order=np.vstack([perm,perm[::-1]])
 for pair in order:
  p=np.zeros(P);p[:4]=[.65,.5,.4,.35];p[pair]=.12
  # OR of two independent Bernoulli input gates, exactly zero in inactive contexts
  q=1-np.sqrt(1-p);g=(rng.random((N,P))<q)|(rng.random((N,P))<q)
  x=g*rng.normal(size=(N,P));y=x@beta+rng.normal(size=N)
  yield x.T@x,x.T@y,p

def run(seed,steps=10):
 methods={'SGD':np.zeros(P),'SGD_decay':np.zeros(P),'gated_normalized':np.zeros(P),'persistent_diagonal':np.zeros(P),'cumulative_joint':np.zeros(P)}
 G=np.zeros((P,P));h=np.zeros(P);seen=np.zeros(P,bool);rows=[]
 for t,(g,v,p) in enumerate(batches(seed)):
  seen|=p>0;G+=g;h+=v;active=p>0
  for name,w in methods.items():
   if name=='persistent_diagonal':w[:]=np.divide(h,np.diag(G)+1,where=np.diag(G)>0,out=np.zeros(P));
   elif name=='cumulative_joint':w[:]=np.linalg.solve(G+np.eye(P),h)
   elif name=='gated_normalized':
    for _ in range(steps):w+=.25*np.divide(v-g@w,np.diag(g)+1,where=active,out=np.zeros(P))
   else:
    for _ in range(steps):w+=.5*((v-g@w)/N-(.015*w if name=='SGD_decay' else 0))
   rare=seen.copy();rare[:4]=False;inactive=rare&~active
   rows.append(dict(seed=seed,steps=steps,batch=t+1,method=name,seen_rare=rare.sum(),rare_mse=np.mean((w[rare]-beta[rare])**2),inactive_mse=np.mean((w[inactive]-beta[inactive])**2) if inactive.any() else np.nan,rare_recovered=np.mean(abs(w[rare]-beta[rare])<.25*beta[rare]),balanced_mse=np.mean((w[seen]-beta[seen])**2)))
 return rows
if __name__=='__main__':
 df=pd.DataFrame([r for s in range(20) for steps in (1,10,50) for r in run(20261216+s,steps)]);df.to_csv('results/gated_memory_runs.tsv',sep='\t',index=False);s=df[df.batch==B].groupby(['steps','method'])[['rare_mse','inactive_mse','rare_recovered','balanced_mse']].mean();s.to_csv('results/gated_memory_summary.tsv',sep='\t');print(s.round(4).to_string())
