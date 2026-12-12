"""Explore the complete partition lattice of contextual computational graphs.
Each subset has a quotient subspace, trained on training data only. Validation
chooses ranks, residual counts, and the partition. No test-based selection.
"""
from quotient_subspace import *
from functools import lru_cache

def run2(seed,kind,noise):
 x,g,y,tr,va,te,rare,ys,G,rng=make(seed,kind,noise);d=x.shape[1];H=hinges(x); Q=[];allmask=(1<<G)-1
 for j in range(G):
  ix=tr[g[tr]==j];B=basis(x[ix],None,'dense');coef=solve(np.c_[B,H[ix]],y[ix],5.);Q.append(mat(coef[1+d:B.shape[1]],d))
 options={}
 for mask in range(1,allmask+1):
  js=[j for j in range(G) if mask>>j&1];joint=sum(Q[j]@Q[j] for j in js);opts=[]
  for rank in [0,1,2,3,4,6]:
   U=top(joint,rank) if rank else None;B=basis(x,U,'lowrank' if rank else 'linear');stats={}
   for j in js:
    ix=tr[g[tr]==j];iv=va[g[va]==j];it=te[g[te]==j];ir=it[rare[it]];chosen=[];vals=[]
    for nr in range(5):
     A=np.c_[B,H[:,chosen]];c=solve(A[ix],y[ix],2.);pred=A@c
     if nr in [0,1,2,4]:vals.append((np.sum((pred[iv]-y[iv])**2)/len(va),len(c)+nr,np.sum((pred[it]-y[it])**2),np.sum((pred[ir]-y[ir])**2),nr))
     r=y[ix]-pred[ix];scores=np.abs(H[ix].T@r)/np.sqrt((H[ix]**2).sum(0)+1e-8);scores[chosen]=-1;chosen.append(int(np.argmax(scores)))
    stats[j]=vals
   opts.append((rank,stats))
  options[mask]=opts
 rows=[]
 for lam in [0.,.0003,.001,.003]:
  best={}
  for mask,opts in options.items():
   cand=[]
   for rank,stats in opts:
    a=np.array([min(vals,key=lambda v:v[0]+lam*v[1]) for vals in stats.values()]).sum(0);a[1]+=d*rank;# one discrete mask per group charged to size
    a[1]+=1
    cand.append((a[0]+lam*a[1],a,rank))
   best[mask]=min(cand,key=lambda v:v[0])
  @lru_cache(None)
  def dp(mask):
   if mask==0:return 0.,[]
   lo=mask&-mask;sub=mask;res=[]
   while sub:
    if sub&lo:
     c,p=dp(mask^sub);res.append((c+best[sub][0],p+[sub]))
    sub=(sub-1)&mask
   return min(res,key=lambda v:v[0])
  for method,partition in [('all_shared',[allmask]),('independent',[1<<j for j in range(G)]),('hasse_partition',dp(allmask)[1])]:
   a=sum(best[m][1] for m in partition);ranks=','.join(str(best[m][2]) for m in partition);parts=';'.join(','.join(str(j) for j in range(G) if m>>j&1) for m in partition)
   rows.append((kind,noise,seed,method,lam,int(a[1]),len(partition),ranks,parts,np.sqrt(a[2]/len(te))*ys,np.sqrt(a[3]/sum(rare[te]))*ys if sum(rare[te]) else np.nan,a[0]))
 return rows
if __name__=='__main__':
 rows=[]
 for seed in range(10):
  for k,n in [('shared',.3),('shared',1.5),('mixed',.3),('mixed',1.5),('distinct',.3),('real',0.)]:rows+=run2(seed,k,n)
  print(seed,flush=True)
 df=pd.DataFrame(rows,columns='dataset noise seed method lambda parameters groups ranks partition rmse rare_rmse val_mse'.split());df.to_csv('/mnt/data/quotient_hasse_partitions.tsv',sep='\t',index=False)
 print(df[df['lambda']==.001].groupby(['dataset','noise','method'])[['rmse','parameters','groups','rare_rmse']].mean().round(3).to_string())
 print(df[(df['lambda']==.001)&(df.method=='hasse_partition')].groupby(['dataset','noise','partition']).size())
