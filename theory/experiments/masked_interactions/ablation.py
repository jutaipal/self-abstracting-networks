"""Fresh anchor expansion controls; same discovery, fit, and test samples."""
from experiment import *
import pandas as pd

def trial_ablation(seed):
    rng=np.random.default_rng(seed); alpha=1.3; strong=12.; p=np.arange(1,J+1,dtype=float)**(-alpha);p/=p.sum(); U=np.linalg.qr(rng.normal(size=(D,K)))[0].T
    H=np.zeros((J,K)); H[:,0]=strong*rng.uniform(.8,1.2,J)*rng.choice([-1.,1.],J)
    for j in range(2,J): H[j,1+(j-2)%5]=1.5*rng.choice([-1.,1.])
    T=H@atoms(U); A,B,C=[sample(rng,p,T) for _ in range(3)]; AB=[tuple(a+b for a,b in zip(x,y)) for x,y in zip(A,B)]
    bal=1/(J*np.array([n for _,_,_,n in A])); raw=propose(A,r=3); a=select(A,B,raw,1); af,ae=train(A,a,bal,100)
    random=rng.normal(size=(K-1,D));random/=np.linalg.norm(random,axis=1,keepdims=True)
    # Separate the value of the learned anchor from residual-informed directions.
    starts={'anchor_random':np.vstack([af,random]),'anchor_raw':select(A,B,np.vstack([af,raw]),K),
            'anchor_wide':select(A,B,np.vstack([af,propose(A,r=6),propose(A,r=6,mode='ridge')]),K),
            'anchor_residual':select(A,B,np.vstack([af,raw,propose(A,af,r=3)]),K),
            'unrefined_residual':select(A,B,np.vstack([a,raw,propose(A,a,r=3)]),K)}
    rows=[]
    for name,w in starts.items():
        init_align=np.max((U@w.T)**2,axis=1); w,ev=train(A,w,bal,200); coeff=heads(AB,w); pred=coeff@atoms(w); risk=2*np.sum((pred-T)**2,axis=1); align=np.max((U@w.T)**2,axis=1)
        rows.append(dict(seed=seed,method=name,risk=p@risk,tail=risk[6:].mean(),test_mse=error(C,w,coeff).sum()/N,rare=int(np.sum(align[1:]>.8)),initial_rare=int(np.sum(init_align[1:]>.8)),anchor_align=float((af[0]@U[0])**2),evals=ev+ae))
    return rows
if __name__=='__main__':
    rows=[]
    for seed in range(76100,76108):
        rows+=trial_ablation(seed);print(seed,flush=True)
        pd.DataFrame(rows).to_csv(Path(__file__).parent/'ablation_runs.tsv',sep='\t',index=False)
    s=pd.DataFrame(rows).groupby('method').mean(numeric_only=True).drop(columns='seed');s.to_csv(Path(__file__).parent/'ablation_summary.tsv',sep='\t');print(s.round(6).to_string())
