"""Stable-slope discovery control: score structural support before global weighting."""
from sequence_context_shards import *

def scorer(z,h,conditional=False):
 if conditional:
  hc=h-h.mean(0); singles=hc[:,:P];hc=hc.copy();hc[:,P:]-=singles@np.linalg.lstsq(singles,hc[:,P:],rcond=1e-7)[0];h=hc
 proj=[];hs=[];noise=[]
 for ix in np.array_split(np.arange(h.shape[0]),4):
  a=h[ix]-h[ix].mean(0);ss=(a*a).sum(0);zz=center(z[:,ix]);proj.append((zz@a)/np.maximum(ss,1e-8));hs.append(ss);noise.append(np.var(zz))
 hs=np.array(hs);ok=hs>0.1;nb=ok.sum(0);floor=np.sum(np.where(ok,np.array(noise)[:,None]/np.maximum(hs,1e-8),0),0)/np.maximum(nb,1)**2
 def score(x,j=None):
  sl=np.stack([stats(x,p if j is None else p[:,j:j+1]) for p in proj]);o=ok if j is None else ok[:,j:j+1];n=nb if j is None else nb[j:j+1];f=floor if j is None else floor[j:j+1]
  m=np.sum(sl*o[:,None,:],axis=0)/np.maximum(n,1);v=np.sum((sl-m)**2*o[:,None,:],axis=0)/np.maximum(n-1,1);t=m/np.sqrt(np.maximum(v/np.maximum(n,1)+f,1e-8));t[:,n<3]=0;return t
 return score

def proposals(s,x,z,h,budget,conditional=False,local=True,beam=3):
 score=scorer(z,h,conditional)
 if not local:return np.argsort(-abs(score(x)).max(1))[:budget].tolist(),4*4**K*len(GATES)
 cache={k:kmers(s,k) for k in range(4,K)};cache[K]=x;sc=score(cache[4]);ranked=[];seen=sc.size
 for j in range(h.shape[1]):
  q=set(np.argsort(-abs(sc[:,j]))[:beam].tolist())
  for k in range(5,K+1):
   cand=sorted({v*4+b for v in q for b in range(4)}|{v+b*4**(k-1) for v in q for b in range(4)})
   v=score(cache[k][:,cand],j)[:,0];seen+=len(cand);order=np.argsort(-abs(v))[:beam];q=set(np.array(cand)[order].tolist())
  for rank,i in enumerate(order):ranked.append((rank,-abs(v[i]),cand[i],j))
 ranked.sort();out=[]
 for _,_,m,j in ranked:
  if m not in out:out.append(m)
  if len(out)==budget:break
 return out,4*seen

def run(seed,n,c,budget):
 case='switch_blocks';motifs,ids,g=setup(seed,case);s,x,h,y,_=data(seed*3+1,n,c,motifs,ids,g,case);sv,xv,hv,yv,_=data(seed*3+2,n,c,motifs,ids,g,case);st,xt,ht,yt,ft=data(seed*3+3,n,c,motifs,ids,g,case);z=center(y);truth=set(zip(ids[:NTRUE],g));rare=set(zip(ids[4:NTRUE],g[4:]));truewords=set(ids[:NTRUE]);rows=[]
 for cond,local in itertools.product([False,True],[False,True]):
  ms,work=proposals(s,x,z,h,budget,cond,local);pairs=set(confirm(x,h,y,xv,hv,yv,ms));mse,cm=evaluate(x,h,y,xv,hv,yv,xt,ht,yt,ft,sorted(pairs));name='consensus_'+('shard' if local else 'global')+('_conditional' if cond else '');rows.append(dict(seed=seed,case=case,method=name,proposed=len(ms),motif_proposed=len(set(ms)&truewords),motif_confirmed=len({m for m,j in pairs}&truewords),exact=len(pairs&truth),tail=len(pairs&rare),false=len(pairs-truth),test_mse=mse,mechanism_mse=cm,scores=work))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=6);p.add_argument('--n',type=int,default=2500);p.add_argument('--contexts',type=int,default=192);p.add_argument('--budget',type=int,default=24);p.add_argument('--out',default=str(Path(__file__).with_name('sequence_context_consensus_runs.tsv')));a=p.parse_args();rows=[]
 for i in range(a.reps):
  rows.extend(run(20261217+i,a.n,a.contexts,a.budget));pd.DataFrame(rows).to_csv(a.out,sep='\t',index=False);print(i,flush=True)
 print(pd.DataFrame(rows).groupby('method').mean(numeric_only=True).drop(columns='seed').round(3).to_string())
