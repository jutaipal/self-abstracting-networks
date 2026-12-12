import numpy as np
from itertools import combinations
import csv
from pathlib import Path

def run(seed,noise):
 r=np.random.default_rng(seed); d=12
 X=((np.arange(1<<d)[:,None]>>np.arange(d))&1).astype(np.uint8)
 a,b,c,e,f,g,h,i=r.permutation(d)[:8]
 y=1.4*((X[:,a]|X[:,b])&(X[:,c]|X[:,e]))-1.1*((X[:,f]&X[:,g])|(X[:,h]&X[:,i]))
 mem=r.permutation(len(X)); train,val,test=mem[:400],mem[400:600],mem[600:]; obs=y[mem[:600]]+r.normal(0,noise,600)
 # Only replayed object identities and outputs enter selection.
 M=X[mem[:600]]; base=[M[:,j] for j in range(d)]; full=[X[:,j] for j in range(d)]
 flat=[(tuple(c),None) for k in range(1,5) for c in combinations(range(d),k)]
 pair=[(j,k,op) for j,k in combinations(range(d),2) for op in ('and','or')]
 def op(a,b,o): return a&b if o=='and' else a|b
 P=np.stack([op(base[j],base[k],o) for j,k,o in pair],1)
 # Two nested binary operators, disjoint leaf pairs; no target grouping supplied.
 nested=[(j,k,o) for j,k in combinations(range(len(pair)),2) if not set(pair[j][:2])&set(pair[k][:2]) for o in ('and','or')]
 A=np.column_stack([np.ones(600),np.stack([M[:,c].prod(1) for c,_ in flat],1)])
 B=np.column_stack([A,P,np.stack([op(P[:,j],P[:,k],o) for j,k,o in nested],1)])
 costs=np.array([1]+[len(c)+1 for c,_ in flat]); bc=np.r_[costs,np.full(len(pair),4),np.full(len(nested),8)]
 def fit(D,cost,recursive):
  F=D[:400].astype(float); V=D[400:].astype(float); norms=np.linalg.norm(F-F.mean(0),axis=0); active=[0]; residual=obs[:400]-obs[:400].mean(); best=None
  for _ in range(20):
   score=np.abs(F.T@residual)/np.maximum(norms,1e-9); score[active]=-1; score[norms<1e-9]=-1; active.append(int(score.argmax())); w=np.linalg.lstsq(F[:,active],obs[:400],rcond=None)[0]; residual=obs[:400]-F[:,active]@w
   mse=np.mean((V[:,active]@w-obs[400:])**2); criterion=200*np.log(max(mse,1e-12))+cost[active].sum()*np.log(200)
   if best is None or criterion<best[0]: best=(criterion,active.copy())
  active=best[1]; w=np.linalg.lstsq(D[:,active],obs,rcond=None)[0]
  def evaluate(j):
   if j==0:return np.ones(len(test))
   j-=1
   if j<len(flat):return X[test][:,flat[j][0]].prod(1)
   j-=len(flat)
   if j<len(pair): a,b,o=pair[j];return op(X[test,a],X[test,b],o)
   j-=len(pair); a,b,o=nested[j]; i,k,p=pair[a]; l,m,q=pair[b];return op(op(X[test,i],X[test,k],p),op(X[test,l],X[test,m],q),o)
  pred=np.stack([evaluate(j) for j in active],1)@w
  return np.sqrt(np.mean((pred-y[test])**2)),int(cost[active].sum()),len(active)-1,sum(j>len(flat)+len(pair) for j in active)
 return (seed,noise,*fit(A,costs,False),*fit(B,bc,True))
if __name__=='__main__':
 rows=[run(s,n) for n in (0,.2) for s in range(5)]
 with open(Path(__file__).with_suffix('.tsv'),'w') as f:
  w=csv.writer(f,delimiter='\t');w.writerow('seed noise flat_rmse flat_cost flat_rules flat_nested recursive_rmse recursive_cost recursive_rules recursive_nested'.split());w.writerows(rows)
 for n in (0,.2): print(n,np.mean([r[2:] for r in rows if r[1]==n],0))
