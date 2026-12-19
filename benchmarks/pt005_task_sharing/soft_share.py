"""PT006. Calibrate continuous task contrasts on the fixed PT005 model."""
import night_share as ns
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

RANKS=(0,1,2,4)
K=ns.T-1
FULL=np.ones(K)

def components(x,a,basis):
    # A rank-r prefix adds the first r increments. Keep PT005 endpoint arithmetic.
    predictions=[ns.forward(x,ns.shrink(a,r,basis))[0].astype(float)
                 for r in range(K+1)]
    return predictions[0],np.diff(predictions,axis=0)

def combine(base,deltas,w):
    return base+np.einsum('k,ktij->tij',w,deltas)

def objective(w,base,deltas,t):
    out=combine(base,deltas,w)
    z,b=out.transpose(2,0,1)
    m,y=t.transpose(2,0,1)
    n=m.sum()
    if n==0:
        raise ValueError('Calibration has no positives')
    residual=m*(b-y)
    loss=(np.logaddexp(0,z)-m*z).mean()+.5*(residual**2).sum()/n
    grad=np.stack(((ns.sigmoid(z)-m)/m.size,residual/n),axis=-1)
    return loss,np.einsum('ktij,tij->k',deltas,grad)

def fit(base,deltas,t):
    opt=minimize(objective,np.full(len(deltas),.5),args=(base,deltas,t),
                 method='L-BFGS-B',jac=True,bounds=[(0.,1.)]*len(deltas),
                 options={'gtol':1.e-8,'ftol':1.e-13,'maxiter':200})
    if not opt.success or not np.isfinite(opt.fun):
        raise RuntimeError(str(opt.message))
    if np.max(np.abs(opt.x-np.clip(opt.x-opt.jac,0,1)))>1.e-5:
        raise RuntimeError('Large projected gradient')
    return opt.x

def choose(base,deltas,t,y):
    prefixes={r:(np.arange(K)<r).astype(float) for r in RANKS}
    def proxy(w):
        return ns.aggregate(ns.quality(y,combine(base,deltas,w).astype('f'),.5))
    hard=max(prefixes.values(),key=proxy)
    hard_loss=min(prefixes.values(),key=lambda w:objective(w,base,deltas,t)[0])
    scalar=fit(base,deltas.sum(axis=0,keepdims=True),t)[0]*FULL
    soft=fit(base,deltas,t)
    if objective(soft,base,deltas,t)[0]>min(objective(w,base,deltas,t)[0]
                                          for w in (hard_loss,scalar))+1.e-8:
        raise RuntimeError('Nesting violation')
    return dict(multi=FULL,hard=hard,hard_loss=hard_loss,scalar=scalar,soft=soft)

def trial(spec):
    seed,case,n=spec
    data=ns.generate(seed,case,n,64)
    (x,y),_,(c,cy),(test,ty)=data
    a,info=ns.train(data,'multi',seed,96,60,8,256)
    basis=ns.function_basis(a,x)
    scale=ns.targets(y)[1]
    base,ds=components(c,a,basis)
    ct=ns.targets(cy,scale)[0].astype(float)
    settings={}
    for size in (128,2048):
        settings[size]=choose(base[:,:size],ds[:,:,:size],ct[:,:size],cy[:,:size])
    # Every setting fixed before looking at test scores.
    tb,td=components(test,a,basis)
    tt=ns.targets(ty,scale)[0].astype(float)
    rows=[]
    for size,methods in settings.items():
        for method,w in methods.items():
            out=combine(tb,td,w).astype('f')
            q=ns.quality(ty,out,.5)
            rows.append(dict(seed=seed,condition=case,n=n,cal=size,method=method,
                             ap=q[:,0].mean(),rho=q[:,1].mean(),worst_ap=q[:,0].min(),
                             worst_rho=q[:,1].min(),loss=objective(w,tb,td,tt)[0],
                             cal_loss=objective(w,base[:,:size],ds[:,:,:size],ct[:,:size])[0],
                             **{f'w{k+1}':v for k,v in enumerate(w)},
                             best_epoch=info['best_epoch'],ops_to_best=info['ops_to_best']))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--out',type=Path,default=Path('pt006.tsv'))
    args=p.parse_args()
    specs=[(73001+i,c,2048) for i in range(48) for c in ('mixed','shared','conflict','unrelated')]
    specs.extend((73001+i,'mixed',8192) for i in range(48))
    rows=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for j,result in enumerate(pool.map(trial,specs),1):
            rows.extend(result)
            if j%12==0:
                ns.atomic(args.out,ns.tsv(rows))
                print(j,'of',len(specs),flush=True)
    ns.atomic(args.out,ns.tsv(rows))

if __name__=='__main__':
    main()
