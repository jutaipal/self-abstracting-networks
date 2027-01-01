"""Search on mixed observations only. Freeze all surviving rules, including aliases."""
import json
from itertools import product
import numpy as np
from terrain import SEEDS,OUT,save,dump,points,distances,observe,layout,ports

TOL = 1.e-9
LAWS = list(product(range(3),range(3),range(3),(1,2,3),(-1,0,1),(-1,0,1)))
READ = {"cos":np.cos,"double":lambda x:np.cos(2*x),"square":lambda x:np.cos(x)**2,
        "flat":lambda x:np.ones_like(x),"absolute":lambda x:abs(np.sin(x))}


def phase(law,factors,r,v):
    a,b,c,p,l,k = law
    return np.prod(factors**[a,b,c],axis=1)*((r**(-p)+l*r+k)@v)


def predictions(laws,factors,r,v):
    # Factor across powers of the global coordinates for cheap batch evaluation.
    indices = np.asarray(laws)
    scale = (factors[None,:,:]**indices[:,None,:3]).prod(axis=2)
    bases = np.array([(r**(-p))@v for p in (1,2,3)])
    return scale*(bases[indices[:,3]-1]+indices[:,4,None]*(r@v)+indices[:,5,None]*sum(v))


def study(seed,world,meta,report,trace,null,design):
    _,ops = ports(seed)
    edges,order,_ = layout(seed,2,ops)
    case = meta["cases"]["ring2"]
    assert json.loads(json.dumps(edges))==case["edges"]
    v, = np.array(case["basis"])
    inp = points(seed*30,2,48,collinear=True)
    f = inp[0]
    r = distances(*inp[1:],order)
    angles,y = observe(seed*30+1,inp,order,world)
    z = angles@v
    U = np.exp(1j*predictions(LAWS,f,r,v))
    obs = np.exp(1j*z)
    losses = abs(U-obs).max(axis=1)
    fits = [l for i,l in enumerate(LAWS) if losses[i]<=TOL]
    funcs = [key for key,fn in READ.items() if max(abs(fn(z)-y))<=TOL]
    assert len(funcs)==1 and fits
    name, = funcs
    # Reassign whole output records together. No breaking a gauge orbit into train/test.
    rng = np.random.default_rng(seed+12000)
    for rep in range(99):
        shuffled = rng.permutation(len(y))
        err = abs(U-obs[shuffled]).max(axis=1).min()
        err2 = min(max(abs(h(z)-y[shuffled])) for h in READ.values())
        null.append(dict(seed=seed,world=world,rep=rep,best_phase=err,best_read=err2))
    for i in range(len(f)):
        trace.append(dict(seed=seed,world=world,stage="line",index=i,factors=f[i].tolist(),
                        distance=r[i].tolist(),observed=angles[i].tolist(),readout=y[i]))
    # Collapse the unobservable constant offset before optimizing separation.
    # Equivalence follows from sum(v)=0. Retain every original law for filtering.
    assert sum(v)==0
    representatives = sorted({(*x[:-1],0) for x in fits})
    batch = points(seed*30+2,2,512)
    coord = distances(*batch[1:],order)
    values = READ[name](predictions(representatives,batch[0],coord,v))
    gaps = np.diff(np.sort(values,axis=0),axis=0).min(axis=0)
    j = int(gaps.argmax())
    assert gaps[j]>2*TOL
    # Only the selected readout is used, never the candidate settings' answers.
    query = tuple(x[j:j+1] for x in batch)
    ignored,reading = observe(seed*30+3,query,order,world)
    line = READ[name](predictions(fits,query[0],coord[j:j+1],v))[:,0]
    final = [l for l,t in zip(fits,line) if abs(t-reading[0])<=TOL]
    if len({l[:-1] for l in final})!=1:
        raise ValueError("unidentified action even after the intervention")
    rule = next(l for l in final if l[-1]==0)  # explicit zero convention
    design.append(dict(seed=seed,world=world,index=j,position_A=query[1][0].tolist(),
                  position_B=query[2][0].tolist(),factors=query[0][0].tolist(),distances=coord[j].tolist(),
                  alternatives=representatives,predictions=values[:,j].tolist(),observed=reading[0]))
    report.append(dict(seed=seed,world=world,readout=name,line_matches=len(fits),remaining=len(final),
        selected_min_gap=gaps[j],median_random_gap=float(np.median(gaps)),only_offset=len(set(l[-1] for l in final)),
        naive_error=max(abs(READ[name](angles.sum(axis=1))-y)),
        no_mass_best=min(e for l,e in zip(LAWS,losses) if l[0]==0 or l[1]==0)))
    return dict(readout=name,initial=fits,survive=final,convention=rule)


def main():
    all_cases = json.loads((OUT/"invariants.json").read_text())
    report,trace,null,design = [],[],[],[]
    frozen = {}
    for seed in SEEDS:
        frozen[str(seed)] = {world:study(seed,world,all_cases[str(seed)],report,trace,null,design)
                              for world in ("primary","alternate")}
    dump("rules.json",frozen)
    dump("interventions.json",design)
    save("fit.tsv",report)
    save("mixed.tsv.gz",trace)
    save("null.tsv.gz",null)


if __name__=="__main__":
    main()
