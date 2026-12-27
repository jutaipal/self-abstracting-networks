"""Paired hidden-width study of reversible edits."""
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
import rollback as r

WIDTHS = (3,7)
FIRST, COUNT = 83101,24
OUT = Path('width')
HEADER = ['width',*r.SCORE,'train_rmse','fork_rmse','hit']
EVENT = ['width',*r.LOG]


def baseline(seed,kind,poison,widths=WIDTHS,dataset=None):
    """GD from step zero at both widths. All paths active. No external templates."""
    y,train,_,test,truth,block,_,_,_,rng,_ = (r.world(seed,512,'weak' if kind=='wrong' else kind)
        if dataset is None else dataset(seed,kind))
    if poison:
        y[~train] = np.nan
    n = len(train)
    W = train*(n/train.sum())
    target = np.where(train,y,0.)
    rare,other = test & (block!=0),test & (block==0)
    h = .25 if kind in ('weak','wrong','null') else .8
    x,z = r.initial_factors(seed,rng,max(widths),n)
    a,b = np.zeros((2,n))
    out = []
    # The same nested initial factors as for the edited arms, including a live third path.
    for width in widths:
        U,V = x[0,:,:width].copy(),z[0,:,:width].copy()
        a.fill(0.)
        b.fill(0.)
        for t in range(max(r.READS)+1):
            pred = a[:,None]+b+U@V.T
            if t==r.FORK:
                fork = np.sqrt(np.mean((pred[train]-target[train])**2))
            if t in r.READS:
                assert np.isfinite(pred).all()
                err = pred-truth
                signal = err if kind=='null' else err+block
                out.append(r.fmt((width,seed,t,'gd','gd',
                    *(np.sqrt(np.mean(err[m]**2)) for m in [test,rare,other]),
                    (signal[rare]*np.sign(block[rare])>=h).mean(),
                    (abs(err[other])>=h).mean(),(abs(err[test])>1.6).mean(),
                    np.maximum(abs(err[test])-1.6,0.).mean(),0,
                    np.sqrt(np.mean((pred[train]-target[train])**2)),fork,-1)))
            if t==max(r.READS):
                break
            g = W*(target-pred)
            du = g@V-r.L*U
            V += r.LR*(g.T@U-r.L*V)
            U += r.LR*du
            a += r.LR*(g.sum(1)-r.L*a)
            b += r.LR*(g.sum(0)-r.L*b)
    return out


def pair(spec,poison=False,widths=WIDTHS,dataset=None):
    seed,kind = spec
    rows,events = baseline(seed,kind,poison,widths,dataset),[]
    for w in widths:
        d = {}
        scores,log = r.run(spec,poison=poison,width=w,diagnostics=d,dataset=dataset)
        for row in scores:
            _,t,m,p = row[:4]
            rows.append([str(w),*row,*r.fmt((d[int(t),m,p],d['fork_rmse'],d['hit']))])
        events.extend([[str(w),*e] for e in log])
    return rows,events


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(4) as pool:
        for kind in r.KINDS:
            with (OUT/(kind+'.tsv')).open('w') as f,(OUT/(kind+'_events.tsv')).open('w') as h:
                a,b = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (f,h))
                a.writerow(HEADER)
                b.writerow(EVENT)
                for rows,events in pool.map(pair,[(s,kind) for s in range(FIRST,FIRST+COUNT)]):
                    a.writerows(rows)
                    b.writerows(events)
                    f.flush()
                    h.flush()
            print(kind,round(perf_counter()-start,2),flush=True)
