#!/usr/bin/env python3
"""CPT009: keep supported task-private corrections dormant on transfer."""
from residual_repair import *

SIZES=(80,160);RECURRENCE=(0.,.5,1.);METHODS=('never','all','optional_1se','optional_2se')

def run(seed,A,p,T,P,order,k,separate=False):
    bank,R=choose_initial(seed,A,p,T,P,order,k)
    if bank.shape[1]!=2:raise ValueError(f"seed {seed}: {bank.shape[1]} groups")
    rng=np.random.default_rng(np.random.SeedSequence([seed,7621]))
    X,V,U,UV,E=[(rng.random((n,len(P)))<P).astype(float) for n in (400,150,160,100,1600)]
    other=np.flatnonzero(T[:,order[:2]].sum(1)==0);private=tuple(sorted(rng.choice(other,2,replace=False)))
    def effect(x):
        q=x-P;a,b=private
        return 2.5*q[:,a]-2*q[:,b]+2*q[:,a]*q[:,b]
    def next_task(x):
        z=(x-P)@T;a,b=order[:2]
        return -1.8*z[:,a]+3.2*z[:,b]-3.0*z[:,a]*z[:,b]+1.4*z[:,a]**2
    def F(x,raw):
        z=(x-p)@bank
        if raw and separate:
            q=(x-p)[:,raw];i,j=np.triu_indices(len(raw),1)
            return np.column_stack((quad(z),q,q[:,i]*q[:,j]))
        if raw:z=np.column_stack((z,(x-p)[:,raw]))
        return quad(z)
    def fit(x,y,v,vy,t,raw):
        return fit_reference(F(x,raw),y,F(v,raw),vy,F(t,raw),F(R,raw))
    y=true_task(X,T,P,order,'repeat')[0]+effect(X)+rng.normal(0,1.5,len(X))
    vy=true_task(V,T,P,order,'repeat')[0]+effect(V)+rng.normal(0,1.5,len(V))
    cur=fit(X,y,V,vy,X,())
    scores=rank_residual_local(X-p,F(X,()),y-cur[2])
    proposed=tuple(sorted(np.argsort(-scores)[:2]))
    cand=fit(X,y,V,vy,X,proposed);diff=cur[1]-cand[1]
    learned=proposed if diff.mean()>max(.003,diff.std(ddof=1)/np.sqrt(len(diff))) else ()
    un=rng.normal(0,1.5,len(U));vn=rng.normal(0,1.5,len(UV))
    rows=[]
    for scale in RECURRENCE:
        target=next_task(U)+scale*effect(U)+un;val=next_task(UV)+scale*effect(UV)+vn;truth=next_task(E)+scale*effect(E)
        for n in SIZES:
            base=fit(U[:n],target[:n],UV,val,E,())
            full=fit(U[:n],target[:n],UV,val,E,learned) if learned else base
            d=base[1]-full[1];m=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(len(d)))
            for method in METHODS:
                active=bool(learned) and (method=='all' or (method.startswith('optional') and m>max(.003,(2 if method=='optional_2se' else 1)*se)))
                pred=full if active else base
                rows.append(dict(seed=seed,n_train=n,recurrence=scale,method=method,iid_excess=float(np.mean((pred[2]-truth)**2)),
                    private_available=len(learned),private_features_recovered=len(set(learned)&set(private)),
                    active=int(active),target_coefficients=pred[3],retained_private_links=len(learned),validation_gain=m,validation_se=se))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--first',type=int,default=68920);p.add_argument('--seeds',type=int,default=16);p.add_argument('--out',type=Path,default=Path('private_results'));p.add_argument('--separate',action='store_true');a=p.parse_args()
    rows=[];skipped=[]
    for seed in range(a.first,a.first+a.seeds):
        A,pop,T,P,order,k,sec=learn_source(seed)
        try:rows+=run(seed,A,pop,T,P,order,k,a.separate)
        except ValueError as err:skipped.append(str(err));print(err,flush=True);continue
        write_rows(a.out/'runs.tsv',rows);print(seed,flush=True)
    g=defaultdict(list)
    for r in rows:g[r['recurrence'],r['n_train'],r['method']].append(r)
    means=[]
    for (r,n,m),rr in sorted(g.items()):
        z=dict(recurrence=r,n_train=n,method=m,n=len(rr))
        for key in ('iid_excess','private_available','private_features_recovered','active','target_coefficients','retained_private_links','validation_gain','validation_se'):
            z[key]=float(np.mean([q[key] for q in rr]))
        means.append(z)
    write_rows(a.out/'means.tsv',means)
    (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,recurrence=RECURRENCE,n_train=SIZES,nval=100,initial_train=400,initial_val=150,noise=1.5,methods=METHODS,skipped=skipped,separate=a.separate),indent=2)+'\n')
if __name__=='__main__':main()
