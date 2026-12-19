"""Replication on fresh seeds. Select each policy on validation, score only its winner."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import deep
import circular as c
from run import write

GAINS = (-.15,.05,.15,.30)
SOURCES = ('long','signed','adjacent','rank1','shuffle','tonic')


def candidates(xx,vx,tx,net,seed,policy):
    """Prediction generator for one policy. Validation and test use the same map."""
    maps = c.calibrate(xx,net,seed)
    yield 'off',0.,0,deep.forward(vx,net)[1],deep.forward(tx,net)[1]
    first = deep.forward(xx,net)[0][0]
    # Fit a local affine predictor of each return signal without labels.
    u = np.column_stack([first,np.ones(len(first))])
    inverse = np.linalg.pinv(u)
    frozen = deep.forward(xx,net)[0]
    for name in SOURCES:
        src,f = maps[name]
        if src:
            raw = frozen[src-1]@f
            local = inverse@raw
            rnd = np.random.default_rng([seed,188,SOURCES.index(name)])
            shuffled = rnd.permutation(f)
            shuffled *= np.linalg.norm(raw)/max(1e-12,np.linalg.norm(frozen[src-1]@shuffled))
        for gain in GAINS:
            matrix = f*(gain/.15)
            paths = []
            for x in (xx,vx,tx):
                z = x@net[0][0]+net[0][1]
                paths.append((z,np.maximum(z,0.)))
            for step in range(1,4 if src else 2):
                new = []
                for z,h in paths:
                    if not src:
                        delta = matrix
                    elif policy=='local':
                        delta = (h@local[:-1]+local[-1])*(gain/.15)
                    elif policy=='bias':
                        delta = raw.mean(0)*(gain/.15)
                    else:
                        a = h
                        for j in range(1,src):
                            a = np.maximum(a@net[j][0]+net[j][1],0.)
                        delta = a @ (shuffled*(gain/.15) if policy=='random' else matrix)
                    new.append((z,np.maximum(z+delta,0.)))
                paths = new
                if step in (1,3):
                    yield name,gain,step,deep.forward(paths[1][1],net[1:])[1],deep.forward(paths[2][1],net[1:])[1]


def one(job):
    scale,seed = job
    x,y,xx,yy,vx,tx,eff = deep.challenge(seed,scale)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    p,v = deep.forward(tx,net)[1],deep.forward(vx,net)[1]
    rows = []

    def score(policy,active,gain,steps,validation,pred):
        rare = eff[:,1]>0
        rows.append(dict(seed=seed,scale=scale,policy=policy,active=active,gain=gain,steps=steps,
                         validation=np.mean((validation-y)**2),**deep.metrics(pred,eff),
                         rare=np.mean((pred[rare]-eff[rare]@[2.,-3.])**2)))

    score('ff','off',0.,0,v,p)
    a,b = np.linalg.lstsq(np.column_stack([v,np.ones(len(v))]),y,rcond=None)[0]
    score('affine','output',a,0,a*v+b,a*p+b)
    h,pred = deep.forward(xx,net)
    coef,bias = deep.ridge_residual(h[-1],yy-pred)
    score('readout','H4',1.,0,v+deep.forward(vx,net)[0][-1]@coef+bias,
          p+deep.forward(tx,net)[0][-1]@coef+bias)
    for policy in ('feedback','local','bias','random'):
        options = list(candidates(xx,vx,tx,net,seed,policy))
        choose = lambda rows: min(rows,key=lambda r:np.mean((r[3]-y)**2))
        score(policy,*choose(options))
        if policy=='feedback':
            score('once',*choose([r for r in options if r[2]<=1]))
            score('long_only',*choose([r for r in options if r[0] in ('long','signed','rank1','off')]))
    return rows


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=6)
    args = ap.parse_args()
    jobs = [(a,s) for s in range(9701,9733) for a in (1,3,5,10)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i,r in enumerate(pool.map(one,jobs),1):
            rows.extend(r)
            if i%16==0:
                print(i,len(jobs),flush=True)
    write('choice.tsv',rows)
