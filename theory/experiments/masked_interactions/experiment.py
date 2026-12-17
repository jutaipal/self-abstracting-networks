"""Signal-induced masking: one-pass vs alternating discovery, same square network."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np
import csv, argparse, time
from pathlib import Path
from scipy.optimize import minimize
D=20; K=6; J=12; N=2400
I,L=np.triu_indices(D); P=len(I); SCALE=np.where(I==L,1.,np.sqrt(2.))
def atoms(W): return W[:,I]*W[:,L]*SCALE
def matrix(v):
    a=np.zeros((D,D)); a[I,L]=v/SCALE; a[L,I]=v/SCALE; return a
def sample(rng,p,T):
    data=[]
    for j,n in enumerate(rng.multinomial(N,p)):
        x=rng.normal(size=(n,D)); z=x[:,I]*x[:,L]; z[:,I==L]-=1; z*=SCALE
        y=z@T[j]+rng.normal(size=n)
        data.append((z.T@z,z.T@y,y@y,n))
    return data
def heads(A,W):
    F=atoms(W); return np.stack([np.linalg.solve(F@G@F.T+.3*np.eye(len(W)),F@h) for G,h,_,_ in A])
def error(A,W,H):
    F=atoms(W); return np.array([s-2*h@v+v@G@v for (G,h,s,n),v in zip(A,H@F)])
def train(A,W,wt,steps):
    k=len(W); H=heads(A,W)
    def loss(par):
        w=par[:k*D].reshape(k,D); h=par[k*D:].reshape(J,k); F=atoms(w); v=h@F
        r=np.stack([G@vv-hh for (G,hh,_,_),vv in zip(A,v)])*wt[:,None]
        f=.5*np.dot(wt,error(A,w,h)); g=h.T@r; gw=np.stack([2*matrix(gg)@ww for gg,ww in zip(g,w)])
        return f+1e-5*(par@par),np.r_[gw.ravel(),(r@F.T).ravel()]+2e-5*par
    sol=minimize(loss,np.r_[W.ravel(),H.ravel()],jac=True,method='L-BFGS-B',options={'maxiter':steps,'ftol':1e-11,'gtol':1e-8})
    w=sol.x[:k*D].reshape(k,D); w/=np.maximum(np.linalg.norm(w,axis=1,keepdims=True),1e-12)
    return w,sol.nfev

def propose(A,W=None,r=3,mode='moment'):
    H=heads(A,W)@atoms(W) if W is not None else np.zeros((J,P))
    vals=[]; pooled=np.zeros(P)
    for j,(G,h,_,n) in enumerate(A):
        res=h-G@H[j]; pooled+=res
        if mode=='ridge': res=np.linalg.solve(G+10*np.eye(P),res)
        e,v=np.linalg.eigh(matrix(res)); vals.extend(v[:,np.argsort(abs(e))[-r:]].T)
    e,v=np.linalg.eigh(matrix(pooled)); vals.extend(v[:,np.argsort(abs(e))[-r:]].T)
    return np.array(vals)

def select(A,B,C,k):
    F=atoms(C); G=np.stack([g for g,_,_,_ in A]); h=np.stack([h for _,h,_,_ in A]); GB=np.stack([g for g,_,_,_ in B]); hb=np.stack([h for _,h,_,_ in B]); wt=1/np.array([n for _,_,_,n in B])
    GA=np.einsum('ip,jpq,kq->jik',F,G,F,optimize=True); HA=h@F.T
    GV=np.einsum('ip,jpq,kq->jik',F,GB,F,optimize=True); HV=hb@F.T
    chosen=[]
    for _ in range(k):
        ix=np.array([chosen+[i] for i in range(len(C)) if i not in chosen]); a=GA[:,ix[:,:,None],ix[:,None,:]]+.3*np.eye(ix.shape[1]); b=HA[:,ix]; beta=np.linalg.solve(a,b[...,None])[...,0]
        score=np.sum(wt[:,None]*(np.einsum('jci,jcik,jck->jc',beta,GV[:,ix[:,:,None],ix[:,None,:]],beta)-2*np.sum(beta*HV[:,ix],axis=-1)),axis=0)
        chosen.append(int(ix[np.argmin(score),-1]))
    return C[chosen]

def trial(seed,alpha,strong):
    rng=np.random.default_rng(seed); p=np.arange(1,J+1,dtype=float)**(-alpha);p/=p.sum(); U=np.linalg.qr(rng.normal(size=(D,K)))[0].T
    H=np.zeros((J,K)); H[:,0]=strong*rng.uniform(.8,1.2,J)*rng.choice([-1.,1.],J)
    for j in range(2,J): H[j,1+(j-2)%5]=1.5*rng.choice([-1.,1.])
    T=H@atoms(U); A,B,C=[sample(rng,p,T) for _ in range(3)]; AB=[tuple(a+b for a,b in zip(x,y)) for x,y in zip(A,B)]
    wt=np.ones(J)/N; bal=1/(J*np.array([n for _,_,_,n in A])); W=rng.normal(size=(K,D));W/=np.linalg.norm(W,axis=1,keepdims=True)
    raw=propose(A,r=3); broad=propose(A,r=6); ridge=propose(A,r=6,mode='ridge'); ff=select(A,B,raw,K); wide=select(A,B,np.vstack([broad,ridge]),K)
    models={'one_pass':ff,'wide_one_pass':wide,'oracle':U}; evals={m:0 for m in models}
    def fit(name,w,weight,steps):
        models[name],evals[name]=train(A,w,weight,steps);return models[name]
    mid=fit('holistic_mid',W,wt,150);fit('holistic',mid,wt,150);fit('balanced',W,bal,300);fit('switch_balanced',mid,bal,150)
    starts=[models['balanced']]
    for _ in range(2):
        init=rng.normal(size=(K,D));init/=np.linalg.norm(init,axis=1,keepdims=True);starts.append(train(A,init,bal,300)[0])
    models['balanced_restarts']=min(starts,key=lambda w:np.dot(bal,error(B,w,heads(A,w))));evals['balanced_restarts']=np.nan
    fit('one_pass_joint',ff,bal,300);fit('wide_one_pass_joint',wide,bal,300)
    # Middle: quantitative fit of a partial bank; use residual evidence to expand.
    a=select(A,B,raw,1); af,ae=train(A,a,bal,100)
    partial=select(A,B,np.vstack([af,raw,propose(A,af,r=3)]),K);models['partial_expand']=partial;evals['partial_expand']=ae
    fit('partial_expand_joint',partial,bal,200)
    # Strong constructive control: refit heads, but not feature directions, at each addition.
    bank=a
    for _ in range(K-1):
        bank=select(A,B,np.vstack([bank,raw,propose(A,bank,r=3)]),len(bank)+1)
    models['recursive_feature_first']=bank;evals['recursive_feature_first']=0
    fit('recursive_ff_joint',bank,bal,300)
    # Full trained model repair, compared to simply switching the objective.
    rewrite=select(A,B,np.vstack([mid,raw,propose(A,mid,r=3)]),K);fit('mid_rewrite',rewrite,bal,150)
    rows=[]
    for name,w in models.items():
        pred=heads(AB,w)@atoms(w); risk=2*np.sum((pred-T)**2,axis=1); align=np.max((U@w.T)**2,axis=1)
        rows.append(dict(seed=seed,alpha=alpha,strong=strong,method=name,risk=p@risk,tail=risk[6:].mean(),test_mse=error(C,w,heads(AB,w)).sum()/N,rare=int(np.sum(align[1:]>.8)),evals=evals[name]))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=76000);p.add_argument('--reps',type=int,default=6);p.add_argument('--out',default='runs.tsv');p.add_argument('--conditions',default='1.3:12,1.3:2,0:12');a=p.parse_args()
    rows=[]
    for cond in a.conditions.split(','):
        alpha,strong=map(float,cond.split(':'))
        for seed in range(a.seed,a.seed+a.reps):
            rows+=trial(seed,alpha,strong);print(alpha,strong,seed,flush=True)
            with open(a.out,'w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
    import pandas as pd
    df=pd.DataFrame(rows);s=df.groupby(['alpha','strong','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(a.out.replace('.tsv','_summary.tsv'),sep='\t');print(s.round(4).to_string())
if __name__=='__main__':main()
