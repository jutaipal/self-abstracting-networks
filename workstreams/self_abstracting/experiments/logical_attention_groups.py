"""Attention groups as Boolean predicates: predict completely unseen contexts.
The candidate parity grammar is supplied, not discovered from first principles.
Independent validation contains only training contexts; held-out contexts are
never used for selection. Random masks control for dictionary size.
"""
from discover_attention_groups import *
import argparse
PAR=np.array([(B[:,ids].sum(1)%2)==s for k in (2,3,4) for ids in combinations(range(4),k) for s in (0,1)])

def run(seed,task,noise,hold):
 rng=np.random.default_rng(seed);tr,va,te=data(rng,task,noise)
 held=np.random.default_rng(seed+533).choice(C,hold,replace=False)
 subset=lambda d,m:tuple(a[m] for a in d)
 if hold:
  tr=subset(tr,~np.isin(tr[1],held));va=subset(va,~np.isin(va[1],held));te=subset(te,np.isin(te[1],held))
 rng=np.random.default_rng(seed+881);random=np.array([np.isin(np.arange(C),rng.choice(C,C//2,replace=False)) for _ in PAR])
 out=[];pool=[]
 for name,groups in [('fixed',G),('logical',np.vstack([G,PAR])),('random',np.vstack([G,random]))]:
  a=pursuit(tr,va,te,atoms(np.arange(len(groups)),True),groups)
  r=(a[0],a[1],len(a[2]),sum(a[2][:,0]>=len(G)))
  pool.append(r);out.append((name,*r))
 a=min((search(tr,va,te,p,True) for p in (.2,1.)),key=lambda a:a[0]);r=a[:4];pool.append(r);out.append(('arbitrary',*r))
 out.append(('adaptive',*min(pool,key=lambda a:a[0])))
 return [(seed,task,noise,hold,m,round(np.sqrt(v),6),round(np.sqrt(t),6),k,g) for m,v,t,k,g in out]

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=8);a=p.parse_args()
 with Path(__file__).with_suffix('.tsv').open('a' if a.start else 'w') as f:
  w=csv.writer(f,delimiter='\t',lineterminator='\n');
  if not a.start:w.writerow('seed task noise heldout method val_rmse test_rmse atoms new_groups'.split())
  for seed in range(a.start,a.end):
   for task in ('static','gated','local','parity'):
    for noise in (.3,1.2):
     for hold in (0,4):w.writerows(run(seed,task,noise,hold));f.flush()
   print(seed,flush=True)
