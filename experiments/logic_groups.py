"""Unknown groups of alternative regulatory branches from factorial panels.
Known motif/context branch bank; group identities unknown. Synthetic affinity proxies.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd,itertools,argparse
from scipy.stats import t
from pathlib import Path
P=18; PAIRS=list(itertools.combinations(range(P),2)); M=len(PAIRS)
GROUPS=((0,1,2),(4,5,6),(10,11,12),(15,16,17))
TRUE=np.array([any(i in g and j in g for g in GROUPS) for i,j in PAIRS]); TAIL=TRUE & np.array([i>=10 for i,j in PAIRS])
FREQ=.50/(1+np.arange(P))**.62; BETA=4.5/(1+np.arange(P))**.12

def library(r,n):
 return (r.random((n,P))<FREQ)*r.choice([.5,1.],(n,P),p=[.25,.75])
def calibrate(r,f):
 d=r.uniform(.65,1.35,(12,P));z=f[:,None,:]*d[None,:,:]
 y=z*BETA+r.normal(0,.65,(len(f),1,P))+r.normal(0,1,z.shape)
 return (z*y).sum((0,1))/(z*z).sum((0,1))
def panel(r,beta,n,case,decoys):
 # Four independent libraries/environments, eight independent dose replicates.
 # -(AB-A-B+0) = min(r_i,r_j) for shared max output.
 xx=np.zeros((4,M));xy=xx.copy();slopes=np.zeros((4,M,8));info=np.zeros_like(slopes)
 for b in range(4):
  f=library(r,n)
  for k,(i,j) in enumerate(PAIRS):
   if case=='missing' and i>=15 and j>=15:continue
   a=f[:,i,None]*r.uniform(.65,1.35,(1,8));c=f[:,j,None]*r.uniform(.65,1.35,(1,8));x=np.minimum(a*beta[i],c*beta[j]);real=np.minimum(a*BETA[i],c*BETA[j]);coef=float(TRUE[k])
   if k in decoys and case in ('changing','stable'):coef+=2.5 if case=='stable' or b!=k%4 else -2.5
   z=real*(coef+r.normal(0,.10,(1,8)))+r.normal(0,2.,x.shape)
   q=(x*x).sum(0);h=(x*z).sum(0);slopes[b,k]=np.divide(h,q,out=np.zeros(8),where=q>0);info[b,k]=q;xx[b,k]=q.sum();xy[b,k]=h.sum()
 return xx,xy,slopes,info

def pvalues(panel):
 _,_,s,info=panel;ok=info>0;n=ok.sum(2);mu=(s*ok).sum(2)/np.maximum(n,1);sd=np.sqrt(((s-mu[:,:,None])**2*ok).sum(2)/np.maximum(n-1,1));p=t.sf((mu-.25)/np.maximum(sd/np.sqrt(np.maximum(n,1)),1e-10),np.maximum(n-1,1));p[n<3]=1
 return p.max(0),mu.min(0)
def holm(p):
 keep=[]
 for i,k in enumerate(np.argsort(p)):
  if p[k]>.05/(len(p)-i):break
  keep.append(k)
 return keep

def edges(groups):return np.array([any(i in g and j in g for g in groups) for i,j in PAIRS])
def greedy(gain,allowed=None):
 g=np.zeros((P,P));allow=np.ones((P,P),bool)
 for k,(i,j) in enumerate(PAIRS):g[i,j]=g[j,i]=gain[k];allow[i,j]=allow[j,i]=allowed is None or allowed[k]
 groups=[(i,) for i in range(P)];path=[groups.copy()]
 while len(groups)>1:
  best=None
  for a,b in itertools.combinations(range(len(groups)),2):
   ix=np.ix_(groups[a],groups[b]);v=g[ix].sum()
   if allow[ix].all() and (best is None or v>best[0]):best=(v,a,b)
  if best is None or best[0]<=0:break
  _,a,b=best;groups=[v for j,v in enumerate(groups) if j not in (a,b)]+[groups[a]+groups[b]];path.append(groups.copy())
 return path

def gain(panel):return (2*panel[1]-panel[0]).sum(0)
def pred(f,a,beta,groups):
 r=f[:,:,None]*a.T[None,:,:]*beta[None,:,None];return sum(r[:,g,:].max(1) for g in groups)
def truth_groups():return list(GROUPS)+[(j,) for j in range(P) if all(j not in g for g in GROUPS)]
def trial(seed,n,case):
 r=np.random.default_rng(seed);beta=calibrate(r,library(r,n));order=np.argsort([-FREQ[i]*FREQ[j] for i,j in PAIRS]);decoys=set([k for k in order if not TRUE[k]][:14]);d=panel(r,beta,n,case,decoys);v=panel(r,beta,n,case,decoys);gd,gv=gain(d),gain(v)
 pd,md=pvalues(d);pv,mv=pvalues(v);cand=np.flatnonzero(pd<.10);confirmed=np.zeros(M,bool);confirmed[cand[holm(pv[cand])]]=True
 feature=greedy(gd,confirmed)[-1];path=greedy(gd);glob=max(path,key=lambda g:gv@edges(g));matched=min(path,key=lambda g:abs(edges(g).sum()-edges(feature).sum()));stable=greedy(np.minimum(md,mv)-.25)[-1]
 f=library(r,2*n);a=(r.random((100,P))<.40)*r.uniform(.6,1.4,(100,P));true=pred(f,a,BETA,truth_groups());rows=[]
 for name,g in [('additive',[(j,) for j in range(P)]),('global_max',[tuple(range(P))]),('global_validation',glob),('global_matched',matched),('stable_greedy',stable),('feature_confirm',feature),('oracle',truth_groups())]:
  e=edges(g);z=pred(f,a,beta,g);rows.append(dict(seed=seed,case=case,method=name,edges=int(e.sum()),true=int((e&TRUE).sum()),rare=int((e&TAIL).sum()),false=int((e&~TRUE).sum()),exact_groups=sum(set(q) in [set(x) for x in g] for q in GROUPS),signal_mse=np.mean((z-true)**2),unobserved_inferred=int((e&(d[0].sum(0)==0)).sum()),validation_gain=float(gv@e)))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=8);p.add_argument('--n',type=int,default=1200);p.add_argument('--seed',type=int,default=91500);p.add_argument('--out',default='logic_group_runs.tsv');a=p.parse_args();rows=[]
 for case in ('clean','changing','stable','missing'):
  for seed in range(a.seed,a.seed+a.reps):
   rows+=trial(seed,a.n,case);print(case,seed,flush=True)
 df=pd.DataFrame(rows);df.to_csv(a.out,sep='\t',index=False);s=df.groupby(['case','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(Path(a.out).with_name('logic_group_summary.tsv'),sep='\t');print(s.round(3).to_string())
