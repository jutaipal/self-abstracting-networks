"""Fresh replication with an early one-shot, momentum and a prior stress test."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from plumber import N, L, LR, VISITS, visit, world
from component import proposal, SCALE, PULL

ARMS = ('gd','momentum','early_once','alternate','plumber','hybrid',
        'prior','prior_alternate','prior_plumber','wrong')
HEADER = 'seed kind step arm all rare other signed fp edits'.split()


def run(spec,poison=False):
    seed,kind = spec
    y,mask,check,test,truth,block,bank,wrong,_,rng,_ = world(seed,512,kind)
    if poison:
        y[~mask] = np.nan
    target = np.where(mask,y,0.)
    W = mask*(N/mask.sum())
    rare = test & (block!=0)
    other = test & ~rare
    assert rare.any()
    k = len(ARMS)
    a,b = np.zeros((2,k,N))
    U,V = [np.repeat(rng.normal(0,.12,(1,N,3)),k,axis=0) for _ in range(2)]
    U[6:,:,2] = V[6:,:,2] = 0.
    velocity = [np.zeros_like(x[1]) for x in (a,b,U,V)]
    edits = np.zeros(k,int)
    rows = []
    for t in range(1001):
        pred = a[:,:,None]+b[:,None,:]+U@V.transpose(0,2,1)
        g = W*(target-pred)
        if t in (316,1000):
            assert np.isfinite(pred).all()
            E = pred-truth
            h = .25 if kind=='weak' else .8
            signal = E if kind=='null' else E+block
            metrics = [*(np.sqrt((E[:,m]**2).mean(1)) for m in (test,rare,other)),
                       ((signal[:,rare]*np.sign(block[rare]))>=h).mean(1),
                       (abs(E[:,other])>=h).mean(1)]
            for i,name in enumerate(ARMS):
                rows.append((seed,kind,t,name,*('%.7g'%v[i] for v in metrics),edits[i]))
        if t==1000:
            break
        if t==178:
            assert np.all(pred[6:]==pred[6])
            p,q = np.zeros((2,4,N))
            for i in range(4):
                p[i],q[i] = proposal(mask*(target-pred[6]),mask,bank if i<3 else wrong)
            p *= SCALE
            q *= SCALE
            U[6:,:,2] = p
            assert not np.any(V[6:,:,2])
        if t in VISITS:
            for i in range(2,9):
                arm = ARMS[i]
                if arm=='prior' or (arm.startswith('prior_') and t<214) or (i==2 and t!=56):
                    continue
                _,_,mode,_ = visit('once' if i==2 else arm.removeprefix('prior_'),
                                    W,g[i],U[i],V[i],rng)
                edits[i] += (mode!='none')
            g = W*(target-a[:,:,None]-b[:,None,:]-U@V.transpose(0,2,1))
        gradients = (g.sum(2)-L*a,g.sum(1)-L*b,g@V-L*U,g.transpose(0,2,1)@U-L*V)
        if 178<=t<214:
            gradients[2][6:,:,2] += PULL*(p-U[6:,:,2])
            gradients[3][6:,:,2] += PULL*(q-V[6:,:,2])
        for param,d,m in zip((a,b,U,V),gradients,velocity):
            m *= .9
            m += d[1]
            d[1] = .5*m
            param += LR*d
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool, open('repairs/replicate.tsv','w') as f:
        w = csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(HEADER)
        for kind in ('signal','weak','null'):
            for rows in pool.map(run,[(s,kind) for s in range(80101,80133)]):
                w.writerows(rows)
                f.flush()
            print(kind,flush=True)
