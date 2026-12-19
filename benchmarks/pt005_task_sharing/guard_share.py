"""PT007. Test a two-fold calibration guard on fresh seeds."""
from soft_share import ns, np, components, choose, combine, objective
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

def score(y,base,ds,w):
    return ns.quality(y,combine(base,ds,w).astype('f'),.5).mean(0)

def guard(base,ds,ct,cy):
    # Split between entire independent blocks. Refit rank and weights on
    # each fit partition so neither uses the held-out half's labels.
    halves=[slice(0,1024),slice(1024,2048)]
    diffs=[]
    for fit,check in (halves,halves[::-1]):
        settings=choose(base[:,fit],ds[:,:,fit],ct[:,fit],cy[:,fit])
        def held(name):
            return score(cy[:,check],base[:,check],ds[:,:,check],settings[name])
        diffs.append(held('soft')-held('hard'))
    delta=np.mean(diffs,axis=0)
    final=choose(base,ds,ct,cy)
    accept=bool(np.all(delta>0))
    return dict(hard=final['hard'],soft=final['soft'],
                guard=final['soft' if accept else 'hard']),accept,delta

def trial(spec):
    seed,case=spec
    data=ns.generate(seed,case,2048,64)
    (x,y),_,(c,cy),(test,ty)=data
    a,_=ns.train(data,'multi',seed,96,60,8,256)
    basis=ns.function_basis(a,x)
    scale=ns.targets(y)[1]
    base,ds=components(c,a,basis)
    ct=ns.targets(cy,scale)[0].astype(float)
    choices,accepted,delta=guard(base,ds,ct,cy)
    tb,td=components(test,a,basis)
    tt=ns.targets(ty,scale)[0].astype(float)
    rows=[]
    for method,w in choices.items():
        q=ns.quality(ty,combine(tb,td,w).astype('f'),.5)
        rows.append(dict(seed=seed,condition=case,method=method,accept=int(accepted),
                         check_ap=delta[0],check_rho=delta[1],ap=q[:,0].mean(),
                         rho=q[:,1].mean(),worst_ap=q[:,0].min(),worst_rho=q[:,1].min(),
                         loss=objective(w,tb,td,tt)[0]))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=1)
    args=p.parse_args()
    specs=[(74001+i,c) for i in range(48) for c in ns.CASES]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for j,result in enumerate(pool.map(trial,specs),1):
            rows.extend(result)
            if j%24==0:
                ns.atomic(Path('pt007.tsv'),ns.tsv(rows))
                print(j,'of',len(specs),flush=True)
