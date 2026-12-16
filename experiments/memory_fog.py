"""Memory-first vs features-first: gated Walsh features, IID test.
Exact moment store supports arbitrary degree <=2 features, no retained rows.
"""
from fog_iid import *
from fog_escape import grow
from itertools import combinations
MASK=np.array([1<<i for i in range(D)]+[(1<<i)|(1<<j) for i,j in zip(I,K)],np.int64)
UNIQUE,MAP=np.unique(MASK[:,None]^MASK[None,:],return_inverse=True)
MAP=MAP.reshape(M,M)
# One representative pair for each distinct Walsh moment.
_,FIRST=np.unique(MAP.ravel(),return_index=True)
ROW,COL=np.divmod(FIRST,M)

def generate(r,n,b,rho):
 g=r.choice(J,n,p=P); out=[]
 for j in range(J):
  x=r.choice([-1.,1.],(sum(g==j),D))
  if rho:
   x[:,1::2]=x[:,::2]*np.where(r.random((len(x),D//2))<(1+rho)/2,1.,-1.)
  X=np.column_stack([x,x[:,I]*x[:,K]])
  y=X@b[j]+r.normal(0,SIG[j],len(x));out.append((X,y))
 return out

def memory(data):
 # Store unlabelled input moments and output cross moments. No chosen support.
 out=[]
 for X,y in data:
  g=X.T@X
  out.append((g[ROW,COL].astype(np.int32), X.T@y, float(y@y),len(y)))
 return out

def restore(mem,diagonal=False):
 return [(np.eye(M)*n if diagonal else q[MAP].astype(float),h.copy(),yy,n) for q,h,yy,n in mem]

def pool(*ss):return [tuple(sum(q) for q in zip(*v)) for v in zip(*ss)]

def evidence(st,sv):return confirm(sv,grow(st,[[] for _ in range(J)],'evidence',40)[-1],st)

def constrain(st,allowed):
 # zero out disallowed columns; score() excludes their zero conditional variance.
 out=[]
 for (g,h,yy,n),s in zip(st,allowed):
  k=np.zeros(M,bool);k[s]=1;out.append((g*k[:,None]*k[None,:],h*k,yy,n))
 return out

def trial(seed,n,rho,first_n):
 r=np.random.default_rng(seed);b=np.zeros((J,M));b[0,:2]=[2.5,1.5]
 for j in range(1,J): b[j,D+r.integers(len(I))]=r.choice([-1,1])*1.3
 raw=[generate(r,k,b,rho) for k in (first_n,2*n-first_n,n)]
 test=sufficient(generate(r,10000,b,rho))
 # Independent features-first path on raw-derived statistics, before deleting rows.
 a,v,c=map(sufficient,raw);ab=pool(a,v);abc=pool(a,v,c)
 first=evidence(ab,c);wfirst=coefficients(abc,first)
 empty=[[] for _ in range(J)];old=grow(a,empty,'loss',40)[-1]
 # Optional features-first bounded bank: choose top eight per context on split A.
 bank=[np.argsort(-abs(h))[:8].tolist() for g,h,yy,nn in a]
 bank_ab=constrain(ab,bank);bank_c=constrain(c,bank)
 bank_sel=evidence(bank_ab,bank_c);wbank=coefficients(constrain(abc,bank),bank_sel)
 mem=[memory(d) for d in raw]
 # Explicitly delete training rows and raw-derived matrices before memory-only search.
 del raw,a,v,c,ab,abc,bank_ab,bank_c
 a,v,c=map(restore,mem);ab=pool(a,v);abc=pool(a,v,c)
 reduced=confirm(v,old,a)
 exact=confirm(c,grow(ab,reduced,'evidence',40)[-1],ab)
 mem_first=evidence(ab,c);wmem=coefficients(abc,mem_first)
 assert first==mem_first and np.allclose(wfirst,wmem,rtol=1e-10,atol=1e-10)
 # Active-only memory cannot propose directions not in old graph.
 act=constrain(abc,old)
 # Compact outcome-moment-only memory, with orthogonal population Gram approximation.
 da,dv,dc=[restore(z,True) for z in mem];dab=pool(da,dv);dabc=pool(da,dv,dc)
 dsel=evidence(dab,dc)
 gs=grow(ab,empty,'loss',80);gs=min(gs,key=lambda s:mse(c,coefficients(ab,s)))
 models={'global_restart':coefficients(abc,gs),'active_only_prune':coefficients(act,reduced),
 'features_first':wfirst,'features_first_top8':wbank,'memory_exact_restart':wmem,
 'memory_exact_regrow':coefficients(abc,exact),'memory_diagonal':coefficients(dabc,dsel),
 'oracle':coefficients(abc,[np.flatnonzero(q).tolist() for q in b])}
 # Analytic population Gram under independent 2-bit blocks with within-block correlation rho.
 pm=[]
 for mask in UNIQUE:
  pairs=[(int(mask)>>(2*k))&3 for k in range(D//2)]
  pm.append(0. if any(v in (1,2) for v in pairs) else rho**sum(v==3 for v in pairs))
 pg=np.array(pm)[MAP];rows=[]
 for name,w in models.items():
  nz=abs(w)>1e-7;truth=b!=0;d=w-b
  rows.append(dict(seed=seed,rho=rho,first_n=first_n,method=name,true=int((nz&truth).sum()),false=int((nz&~truth).sum()),excess=float(np.sum(P*np.einsum('ji,ik,jk->j',d,pg,d))),test_mse=mse(test,w)))
 return rows

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=6);p.add_argument('--n',type=int,default=3000);p.add_argument('--seed',type=int,default=117300);p.add_argument('--out',default='memory_fog_runs.tsv');p.add_argument('--resume',action='store_true');args=p.parse_args();rows=pd.read_csv(args.out,sep='\t').to_dict('records') if args.resume and Path(args.out).exists() else []
 done={(r['first_n'],r['rho'],r['seed']) for r in rows}
 for first_n in [args.n,args.n//10]:
  for rho in [0.,.8]:
   for seed in range(args.seed,args.seed+args.reps):
    if (first_n,rho,seed) in done:continue
    rows+=trial(seed,args.n,rho,first_n);pd.DataFrame(rows).to_csv(args.out,sep='\t',index=False);print(first_n,rho,seed,flush=True)
 s=pd.DataFrame(rows).groupby(['first_n','rho','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(Path(args.out).with_name('memory_fog_summary.tsv'),sep='\t');print(s.round(5).to_string());print('moments',len(UNIQUE))
