"""Select shared memory bottleneck rank using independent IID screening.
Linear and centered quadratic responses, power-law gated contexts.
"""
from benchmark import *
RANKS=[0,1,2,3,4,5,6,8,12]

def generate(seed,rank,alpha):
 r=np.random.default_rng(seed); U=np.linalg.qr(r.normal(size=(D,max(rank,1))))[0]; truth=np.zeros((J,2,F)); kind=np.full((J,2),'null',dtype='U8')
 for j in range(J):
  for f in range(2):
   k='shared' if j<6 else r.choice(['shared','private','null'],p=[.55,.20,.25])
   if rank==0 and k!='null': k='private'
   if k!='null':
    u=U[:,(j+f)%rank] if k=='shared' else unit(r.normal(size=D))
    truth[j,f]=direction(u,f)*r.choice([-1.,1.])*1.25
   kind[j,f]=k
 p=np.arange(1,J+1,dtype=float)**(-alpha);p/=p.sum();sd=np.r_[5.,3.5,2.5,1.8,np.full(J-4,.65)]
 return r,truth,kind,p,sd,U

def basis_all(B,local):
 cov=np.zeros((D,D))
 for j in range(J):
  for f in range(2):
   w=local[j,f];u=get_u(w,f);e=local_score(B[j],w)
   cov+=min(max(e-2,0),25)*np.outer(u,u)
 return np.linalg.eigh(cov)[1][:,::-1]

def trial_rank(seed,rank,alpha,n):
 r,T,kind,p,sd,U=generate(seed,rank,alpha)
 A,B,C,V=[stats(sample(r,n,p,sd,T)) for _ in range(4)]
 test=stats(sample(r,12000,p,sd,T)); AB=pool(A,B); ABC=pool(A,B,C); ALL=pool(A,B,C,V)
 # The original rows are no longer retained. All search reads moments.
 local=proposals(A);basis=basis_all(B,local);keep_all=np.ones((J,2),bool)
 candidates={0:(local,np.zeros((J,2),bool))}
 for k in RANKS[1:]:candidates[k]=bank_for(local,restricted_proposals(A,basis[:,:k]),B)
 # C selects rank; D confirms. Use the same fit (A+B) for every candidate.
 losses=[]
 for k in RANKS:
  b,use=candidates[k];w=fitted(AB,select_bank(b,keep_all));losses.append([sse(s,q)/max(s[3],1) for s,q in zip(C,w)])
 losses=np.array(losses);counts=np.array([s[3] for s in C]);valid=counts>5
 # Balanced validation scales by outcome second moment from A+B (no true noise supplied).
 scale=np.maximum([s[2]/max(s[3],1) for s in AB],.2)
 balanced=losses[:,valid]/np.array(scale)[valid]
 global_i=np.argmin(losses@counts); bal_i=np.argmin(balanced.mean(1))
 # paired one-SE heuristic across contexts, NOT a confidence test for model selection
 acceptable=[]
 for i in range(len(RANKS)):
  diff=balanced[i]-balanced[bal_i];se=diff.std(ddof=1)/np.sqrt(len(diff));
  if diff.mean()<=se+1e-12:acceptable.append(i)
 pars_i=min(acceptable)
 choices={'local':0,'fixed3':3,'rank_global':RANKS[global_i],'rank_balanced':RANKS[bal_i],'rank_parsimonious':RANKS[pars_i]}
 if rank in RANKS:choices['known_rank']=rank
 # Diagnostic: true shared subspace, not a blind comparator.
 if rank>0:candidates[-1]=bank_for(local,restricted_proposals(A,U),B);choices['known_basis']= -1
 rows=[]
 for name,k in choices.items():
  b,use=candidates[k];a_rank=rank if k==-1 else k;align=np.linalg.norm(U.T@basis[:,:k])**2/max(rank,1) if k>0 and rank else np.nan
  for confirmed in [False,True]:
   keep=confirm(V,b,ABC,'holm') if confirmed else keep_all
   w=fitted(ALL,select_bank(b,keep));name2=name+('_confirmed' if confirmed else '')
   row=evaluate(seed,'rank',[(name2,w,int(keep.sum()))],T,kind,p,test,align)[0];row.update(true_rank=rank,alpha=alpha,chosen_rank=a_rank,shared_slots=int((use&keep).sum()),query_dim=a_rank+a_rank*(a_rank+1)//2);rows.append(row)
 return rows
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=8);p.add_argument('--n',type=int,default=4000);p.add_argument('--seed',type=int,default=19600);a=p.parse_args();rows=[]
 for rank,alpha in [(1,1.3),(3,1.3),(6,1.3),(0,1.3),(3,0.),(3,2.)]:
  for seed in range(a.seed,a.seed+a.reps):
   rows+=trial_rank(seed,rank,alpha,a.n);pd.DataFrame(rows).to_csv(Path(__file__).with_name('runs.tsv'),sep='\t',index=False)
  print(rank,alpha,'done',flush=True)
  f=pd.DataFrame(rows);s=f.groupby(['true_rank','alpha','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(Path(__file__).with_name('summary.tsv'),sep='\t')
 print(s[['chosen_rank','true','tail','private','risk','test','shared_slots']].round(4).to_string())
