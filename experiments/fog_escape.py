"""Warm-start escape from a noisy selected dictionary; not a neural graph test."""
from fog_iid import *

def grow(st, start, kind, steps):
    s=[list(v) for v in start]; states=[[v.copy() for v in s]]
    scores=[score(st[j],s[j],kind) for j in range(J)]
    for _ in range(steps):
        j,k=np.unravel_index(np.argmax(scores),(J,M))
        if not np.isfinite(scores[j][k]):break
        if kind=='evidence' and scores[j][k]<-np.log(.05/(2*J*M*90)):break
        s[j].append(k); states.append([v.copy() for v in s]); scores[j]=score(st[j],s[j],kind)
    return states

def run(seed,n=3000):
    r=np.random.default_rng(seed); b=np.zeros((J,M));b[0,:2]=[2.5,1.5]
    for j in range(1,J):b[j,D+r.integers(len(I))]=r.choice([-1,1])*1.3
    a,v,c,te=[sufficient(sample(r,k,b,SIG)) for k in [n,n,n,10000]]
    def pool(*ss):return [tuple(sum(q) for q in zip(*v)) for v in zip(*ss)]
    ab=pool(a,v);abc=pool(a,v,c);empty=[[] for _ in range(J)]
    old=grow(a,empty,'loss',40)[-1]
    reduced=confirm(v,old,a)
    expanded=grow(ab,reduced,'evidence',40)[-1]
    restart=grow(ab,empty,'evidence',40)[-1]
    def select(states):return min(states,key=lambda s:mse(c,coefficients(ab,s)))
    models={'old_graph':old,'prune_only':reduced,'continue_global':select(grow(ab,old,'loss',40)),
            'prune_global':select(grow(ab,reduced,'loss',40)),
            'restart_global':select(grow(ab,empty,'loss',80)),
            'evidence_restart':confirm(c,restart,ab),
            'abstract_regrow':confirm(c,expanded,ab),'oracle':[np.flatnonzero(q).tolist() for q in b]}
    rows=[]
    for name,s in models.items():
        w=coefficients(abc,s);nz=abs(w)>1e-7;truth=b!=0
        rows.append(dict(seed=seed,method=name,true=int((nz&truth).sum()),false=int((nz&~truth).sum()),excess=float(np.sum(P[:,None]*(w-b)**2)),test_mse=mse(te,w)))
    return rows

if __name__=='__main__':
    rows=[]
    for seed in range(96300,96304):
        rows+=run(seed);print(seed,flush=True)
    d=pd.DataFrame(rows);d.to_csv(Path(__file__).with_name('fog_escape_runs.tsv'),sep='\t',index=False)
    s=d.groupby('method').mean(numeric_only=True).drop(columns='seed');s.to_csv(Path(__file__).with_name('fog_escape_summary.tsv'),sep='\t');print(s.to_string())
