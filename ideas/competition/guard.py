"""Exploratory paired test. Protect the rare labelled class on validation only."""
import numpy as np
from run import write
import deep
import circular as c
from choose_feedback import GAINS,SOURCES


def test_one(job):
    seed,scale = job
    x,y,xx,_,vx,tx,eff = deep.challenge(seed,scale)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    maps = c.calibrate(xx,net,seed)
    hx = deep.forward(xx,net)[0]
    design = np.column_stack((hx[0],np.ones(len(xx))))
    inv = np.linalg.pinv(design)
    # In this noiseless task the least frequent output is the child class (8/128).
    values,counts = np.unique(y,return_counts=True)
    rare = y==values[counts.argmin()]
    assert rare.sum()==8
    def score(v):
        a,b = np.linalg.lstsq(np.column_stack((v,np.ones(len(v)))),y,rcond=None)[0]
        err = (a*v+b-y)**2
        return err.mean(),err[rare].mean(),a,b

    ref = score(deep.forward(vx,net)[1])
    rows = []
    for policy in ('feedback','local'):
        options = [(ref,'off',0.,0,None)]
        for name in SOURCES:
            src,f = maps[name]
            if policy=='local' and src:
                f = inv @ (hx[src-1]@f)
            for gain in GAINS:
                def forward(arg,steps,src=src,f=f*(gain/.15),policy=policy):
                    z = arg@net[0][0]+net[0][1]
                    h = np.maximum(z,0.)
                    for _ in range(steps):
                        if not src:
                            delta = f
                        elif policy=='local':
                            delta = h@f[:-1]+f[-1]
                        else:
                            for j in range(1,src):
                                h = np.maximum(h@net[j][0]+net[j][1],0.)
                            delta = h@f
                        h = np.maximum(z+delta,0.)
                    return deep.forward(h,net[1:])[1]
                for t in ((1,3) if src else (1,)):
                    options.append((score(forward(vx,t)),name,gain,t,forward))
        for limit in (1,3):
            for guard in (0,1):
                subset = [opt for opt in options if opt[3]<=limit and
                          (not guard or opt[0][1]<=ref[1])]
                (val,rv,a,b),active,gain,t,fn = min(subset,key=lambda opt:opt[0][0])
                test = fn(tx,t) if t else deep.forward(tx,net)[1]
                p = a*test+b
                err = (p-eff@[2.,-3.])**2
                rows.append(dict(seed=seed,scale=scale,policy=policy,limit=limit,
                                 guard=guard,active=active,gain=gain,steps=t,
                                 valid=val,valid_rare=rv,risk=err.mean(),
                                 rare=err[eff[:,1]>0].mean()))
    return rows


if __name__=='__main__':
    write('guard.tsv',[r for s in range(9701,9733) for k in (1,3,5,10) for r in test_one((s,k))])
