"""Blind exact DNA word and TF-gate discovery. No supplied motif or gate identities."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import argparse,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
from scipy.stats import t
P=12; L=36; K=7; NTRUE=8
GATES=[('single',i,i) for i in range(P)]+[(g,i,j) for i,j in itertools.combinations(range(P),2) for g in ('or','and')]
def gates(a):
 return np.column_stack([a[:,i] if g=='single' else np.maximum(a[:,i],a[:,j]) if g=='or' else a[:,i]*a[:,j] for g,i,j in GATES])
def kmers(seq,k):
 n,l=seq.shape; codes=np.zeros((n,l-k+1),np.int32)
 for j in range(k): codes=4*codes+seq[:,j:j+l-k+1]
 x=sparse.csr_matrix((np.ones(codes.size,dtype=np.float32),(np.repeat(np.arange(n),codes.shape[1]),codes.ravel())),shape=(n,4**k));x.data[:]=1
 return x.tocsc()
def setup(seed,case):
 rng=np.random.default_rng(seed); motifs=[]
 while len(motifs)<(48 if case.startswith('switch') else 16):
  m=rng.integers(4,size=K)
  if all(np.sum(m!=v)>=3 for v in motifs):motifs.append(m)
 motifs=np.array(motifs); ids=motifs@(4**np.arange(K-1,-1,-1)); g=[]
 for j in range(NTRUE):
  typ=['single','or','and','single','and','or','and','or'][j]; i=j; q=j+3
  g.append(GATES.index((typ,i,i) if typ=='single' else (typ,i,q)))
 return motifs,ids,np.array(g)
def data(seed,n,c,motifs,ids,g,case):
 rng=np.random.default_rng(seed); s=rng.integers(4,size=(n,L),dtype=np.int8)
 freq=np.r_[.32/(np.arange(NTRUE)+1)**1.35,np.full(len(motifs)-NTRUE,.035 if case.startswith('switch') else .06)]
 for i in range(n):
  hits=np.flatnonzero(rng.random(len(freq))<freq); rng.shuffle(hits)
  for k,j in enumerate(hits[:L//K]): s[i,k*K:k*K+K]=motifs[j]
 x=kmers(s,K); f=x[:,ids].toarray(); p=.72/(np.arange(P)+1)**.65
 a=(rng.random((c,P))<p)*rng.uniform(.5,1.5,(c,P)); h=gates(a)
 signal=(f[:,:NTRUE]*(5/(np.arange(NTRUE)+1)**.25))@h[:,g].T
 bias=f[:,NTRUE:]@np.array([4,-4,3,-3,2,-2,2,-2]) if case=='nuisance' else np.zeros(n)
 nuisance=f[:,NTRUE:]@rng.normal(0,2,(8,c)) if case=='nuisance' else 0
 if case.startswith('switch'):
  nuisance=np.zeros_like(signal)
  blocks=np.array_split(np.arange(c),4 if case=='switch_blocks' else 1)
  for ix in blocks:
   q=rng.integers(len(GATES),size=len(motifs)-NTRUE)
   nuisance[:,ix]=(f[:,NTRUE:]*rng.choice([-8.,8.],len(q)))@h[ix][:,q].T
 y=signal+bias[:,None]+nuisance+rng.normal(0,2,(n,c))
 return s,x,h.astype(np.float32),y.astype(np.float32),signal

def center(y):return y-y.mean(0)-y.mean(1)[:,None]+y.mean()
def projection(z,h):
 hc=h-h.mean(0);hs=(hc*hc).sum(0);return (z@hc)/np.sqrt(np.maximum(hs,1e-8))
def stats(x,proj):
 count=np.asarray(x.sum(0)).ravel(); ss=count-count**2/x.shape[0];score=(x.T@proj)/np.sqrt(np.maximum(ss[:,None],1e-8));score[(count<5)|(count>x.shape[0]-5)]=0;return score

def shard(s,z,h,budget,beam=3,conditional=False,replicated=False):
 cache={k:kmers(s,k) for k in range(4,K+1)}
 if conditional:
  hc=h-h.mean(0); singles=hc[:,:P]; hc=hc.copy()
  # Remove additive single-TF contributions from each pair-gate contrast.
  hc[:,P:]-=singles@np.linalg.lstsq(singles,hc[:,P:],rcond=1e-7)[0]
  h=hc
 if replicated:
  pp=[projection(center(z[:,ix]),h[ix]) for ix in np.array_split(np.arange(h.shape[0]),4)]
  def scores(x,j=None):
   q=np.stack([stats(x,v if j is None else v[:,j:j+1]) for v in pp]);return np.median(q,axis=0)
 else:
  proj=projection(z,h)
  def scores(x,j=None):return stats(x,proj if j is None else proj[:,j:j+1])
 sc=scores(cache[4]);ranked=[];seen=sc.size
 for j in range(h.shape[1]):
  q=set(np.argsort(-abs(sc[:,j]))[:beam].tolist())
  for k in range(5,K+1):
   cand=sorted({v*4+b for v in q for b in range(4)}|{v+b*4**(k-1) for v in q for b in range(4)})
   v=scores(cache[k][:,cand],j)[:,0];seen+=len(cand);order=np.argsort(-abs(v))[:beam];q=set(np.array(cand)[order].tolist())
  for rank,i in enumerate(order):ranked.append((rank,-abs(v[i]),cand[i],j))
 ranked.sort();out=[]
 for _,_,m,j in ranked:
  if m not in out:out.append(m)
  if len(out)==budget:break
 return out,seen*(4 if replicated else 1)

def global_rank(x,z,h,budget):return np.argsort(-abs(stats(x,projection(z,h))).max(1))[:budget].tolist()
def omp(x,z,h,budget):
 hc=h-h.mean(0);selected=[];gatesel=[];r=z.copy()
 for _ in range(budget):
  sc=stats(x,projection(r,h));sc[selected]=0;m,j=np.unravel_index(np.argmax(abs(sc)),sc.shape)
  selected.append(int(m));gatesel.append(int(j));a=x[:,selected].toarray();a-=a.mean(0);b=hc[:,gatesel];gram=(a.T@a)*(b.T@b);rhs=np.sum(a*(z@b),axis=0);w=np.linalg.lstsq(gram,rhs,rcond=1e-8)[0];r=z-(a*w)@b.T
 return selected

def coeff(x,y,ms):
 a=x[:,ms].toarray().astype(float);a-=a.mean(0);return np.linalg.lstsq(a,y-y.mean(0),rcond=1e-7)[0].T

def confirm(x,h,y,xv,hv,yv,ms):
 b=coeff(x,y,ms);bv=coeff(xv,yv,ms);a=h-h.mean(0);av=hv-hv.mean(0);ss=(a*a).sum(0);sv=(av*av).sum(0);b-=b.mean(0);bv-=bv.mean(0)
 r=(a.T@b)/np.sqrt(np.maximum(ss[:,None],1e-8));js=np.argmax(abs(r),axis=0);p=[]
 for i,j in enumerate(js):
  v=av[:,j];den=sv[j];w=(v@bv[:,i])/max(den,1e-8);res=bv[:,i]-v*w;se=np.sqrt((res@res)/max(len(v)-2,1)/max(den,1e-8));p.append(t.sf(np.sign(r[j,i])*w/max(se,1e-12),len(v)-2) if den>1e-6 else 1.)
 keep=[]
 for k,i in enumerate(np.argsort(p)):
  if p[i]>.05/(len(p)-k):break
  keep.append(i)
 return [(ms[i],int(js[i])) for i in keep]

def evaluate(x,h,y,xv,hv,yv,xt,ht,yt,ft,pairs):
 if not pairs:return np.mean(yt**2),np.mean(ft**2)
 ms,js=map(list,zip(*pairs));gram=0;rhs=0
 for xx,hh,yy in [(x,h,y),(xv,hv,yv)]:
  a=xx[:,ms].toarray().astype(float);b=hh[:,js].astype(float);aa=np.column_stack([a,a,np.ones(len(a))]);bb=np.column_stack([b,np.ones_like(b),np.ones(len(b))]);gram=gram+(aa.T@aa)*(bb.T@bb);rhs=rhs+np.sum(aa*(yy@bb),axis=0)
 w=np.linalg.lstsq(gram,rhs,rcond=1e-8)[0];a=xt[:,ms].toarray();b=ht[:,js];pr=(a*w[:len(ms)])@b.T;full=pr+(a@w[len(ms):-1])[:,None]+w[-1];return np.mean((yt-full)**2),np.mean((ft-pr)**2)

def trial(seed,n,c,case,budget):
 motifs,ids,g=setup(seed,case);s,x,h,y,_=data(seed*3+1,n,c,motifs,ids,g,case);sv,xv,hv,yv,_=data(seed*3+2,n,c,motifs,ids,g,case);st,xt,ht,yt,ft=data(seed*3+3,n,c,motifs,ids,g,case);z=center(y)
 sh,work=shard(s,z,h,budget);cs,cwork=shard(s,z,h,budget,conditional=True);gr=global_rank(x,z,h,budget);op=omp(x,z,h,budget);truth=set(zip(ids[:NTRUE],g));rare=set(zip(ids[4:NTRUE],g[4:]));truewords=set(ids[:NTRUE]);rows=[]
 methods=[('shard',sh),('conditional_shard',cs),('global_rank',gr),('global_omp',op),('oracle',list(ids[:NTRUE]))]
 if case=='switch_blocks':
  rs,rwork=shard(s,z,h,budget,conditional=True,replicated=True)
  pp=[projection(center(z[:,ix]),h[ix]) for ix in np.array_split(np.arange(c),4)]
  rg=np.argsort(-abs(np.median(np.stack([stats(x,p) for p in pp]),axis=0)).max(1))[:budget].tolist()
  methods.extend([('replicated_shard',rs),('replicated_global_rank',rg)])
 for name,ms in methods:
  pairs=confirm(x,h,y,xv,hv,yv,ms) if name!='oracle' else list(truth);pairs=set(pairs);mse,cm=evaluate(x,h,y,xv,hv,yv,xt,ht,yt,ft,sorted(pairs));rows.append(dict(seed=seed,case=case,method=name,proposed=len(ms),motif_proposed=len(set(ms)&truewords),motif_confirmed=len({m for m,j in pairs}&truewords),exact=len(pairs&truth),tail=len(pairs&rare),false=len(pairs-truth),test_mse=mse,mechanism_mse=cm,scores=work if name=='shard' else cwork if name=='conditional_shard' else rwork if name=='replicated_shard' else 4*4**K*len(GATES) if name=='replicated_global_rank' else (4**K*len(GATES)*(budget if name=='global_omp' else 1) if name!='oracle' else 0)))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',default=['clean','nuisance','switch']);p.add_argument('--reps',type=int,default=6);p.add_argument('--n',type=int,default=2500);p.add_argument('--contexts',type=int,default=96);p.add_argument('--budget',type=int,default=24);p.add_argument('--out',default=str(Path(__file__).with_name('sequence_context_shards_runs.tsv')));a=p.parse_args();rows=[]
 for case in a.cases:
  for i in range(a.reps):
   rows.extend(trial(20261217+i,a.n,a.contexts,case,a.budget));pd.DataFrame(rows).to_csv(a.out,sep='\t',index=False);print(case,i,flush=True)
 df=pd.DataFrame(rows);s=df.groupby(['case','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(Path(a.out).with_name('sequence_context_shards_summary.tsv'),sep='\t');print(s.round(3).to_string())
