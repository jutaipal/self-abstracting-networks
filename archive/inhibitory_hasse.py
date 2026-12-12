"""Train a graded Hasse network directly, with optional top-down inhibition.
Features are fuzzy partial assignments, output is linear. A rule's signed raw
weight is gated exponentially by absolute raw weights of its strict ancestors
(excluding the all-wildcard bias). Proximal gradient fits raw weights with L1.
The original exact-match memory network supplies all training/validation targets;
truth is used only for evaluation. This is a fixed dictionary, not learned sets.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import argparse,csv,itertools
import numpy as np
from scipy.sparse import csr_matrix


def features(x,p):
    return np.prod(np.where(p[None,:,:]==2,1.,np.where(p[None,:,:]==1,x[:,None,:],1-x[:,None,:])),axis=2)

def graph(d):
    p=np.array(list(itertools.product(range(3),repeat=d)))
    level=(p!=2).sum(1)
    # row: child, column: strict ancestor (transitive closure of cover edges)
    A=csr_matrix((np.all((p[None,:,:]==2)|(p[:,None,:]==p[None,:,:]),axis=2)&(level[:,None]>level[None,:])&(level[None,:]>0)).astype(float))
    return p,level,A

def fit(X,y,A,c,gamma,lam,w,steps):
    # Objective 0.5*MSE + lambda * weighted L1. Bias unpenalised.
    gram=X.T@X/len(y); xy=X.T@y/len(y); yy=y@y/len(y)
    def evaluate(w,grad=False):
        g=np.exp(-gamma*(A@np.abs(w))) if gamma else np.ones_like(w)
        a=w*g; r=gram@a-xy
        f=.5*(a@r-a@xy+yy)
        if grad:
            return f,g*r-gamma*np.sign(w)*(A.T@(a*r))
        return f
    eta=1./max(np.linalg.norm(gram,ord=np.inf),1e-8); old=evaluate(w)+lam*(c@abs(w)); converged=False
    for i in range(steps):
        f,d=evaluate(w,True); e=min(eta*1.1,10.)
        for _ in range(40):
            v=w-e*d; v=np.sign(v)*np.maximum(abs(v)-e*lam*c,0.)
            diff=v-w; val=evaluate(v)
            if val <= f+d@diff+(diff@diff)/(2*e)+1e-12:break
            e*=.5
        obj=val+lam*(c@abs(v)); eta=e
        if np.max(abs(v-w))<1e-6 and abs(old-obj)<1e-9:
            w=v; converged=True; break
        w=v; old=obj
    return w,i+1,converged

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=5);ap.add_argument('--steps',type=int,default=800);ap.add_argument('--output',default='inhibitory_hasse.tsv');args=ap.parse_args()
    p,level,A=graph(5); bias=level==0; c=1+.25*level; c[bias]=0; rows=[]
    for seed in range(args.seeds):
      rng=np.random.default_rng(seed); x=rng.beta(.8,.8,(2200,5)); F=features(x,p); tr=slice(0,120); va=slice(120,200); te=slice(200,None)
      ix=rng.permutation(5); rules=np.full((3,5),2);rules[0,ix[:2]]=[1,0];rules[1,ix[2]]=1;rules[2]=rules[0];rules[2,ix[3:]]=[1,1]
      for exception in (False,True):
        true=features(x,rules)@np.array([2.,-1.,-3. if exception else 0.]); true/=np.std(true[:200]);
        for noise in (0.,.2):
          stored=true[:200]+rng.normal(0,noise,200); scale=np.sqrt(np.mean(F[tr]**2,axis=0)); Z=F/scale
          # scale defines normalised coefficient magnitudes used by inhibition.
          for gamma in (0.,.5,2.):
            w=np.zeros(len(p)); best=None; nconv=0
            # From strong sparsity towards more detailed representations.
            for lam in np.geomspace(.3,.0005,12):
              w,steps,conv=fit(Z[tr],stored[:120],A,c,gamma,lam,w,args.steps);nconv+=conv
              effective=w*np.exp(-gamma*(A@abs(w)))
              val=np.mean((Z[va]@effective-stored[120:])**2)
              active=abs(effective)>1e-5
              # validation alone selects lambda; use small tolerance only to break ties.
              key=(val,int(active.sum()))
              if best is None or key<best[0]:best=(key,w.copy(),effective.copy(),lam,steps,conv)
            _,w,a,lam,steps,conv=best; active=abs(a)>1e-5; exidx=np.flatnonzero(np.all(p==rules[2],axis=1))[0]
            rows.append(dict(seed=seed,exception=int(exception),noise=noise,gamma=gamma,rmse=np.sqrt(np.mean((Z[te]@a-true[te])**2)),validation_rmse=np.sqrt(best[0][0]),active=int(active.sum()),cost=int(np.sum(2+level[active])),specific=int(np.sum(active&(level>=3))),exception_coefficient=a[exidx]/scale[exidx],lambda_=lam,selected_converged=int(conv),converged_candidates=nconv,active_rules=';'.join(''.join('*' if v==2 else str(v) for v in q)+':'+format(t,'.5g') for q,t in zip(p[active],(a/scale)[active]))))
          print(seed,exception,noise,[(r['gamma'],round(r['rmse'],4),r['active']) for r in rows[-3:]],flush=True)
          with open(args.output,'w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
