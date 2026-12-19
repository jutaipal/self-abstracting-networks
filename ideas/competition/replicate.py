"""Separate seeds after choosing single local correction with a rare-case check."""
import numpy as np
from run import write
import guard
import deep
from circular_summary import here,read


def one(seed,scale):
    rows = guard.test_one((seed,scale))
    x,y,_,_,vx,tx,eff = deep.challenge(seed,scale)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    v = deep.forward(vx,net)[1]
    p = deep.forward(tx,net)[1]
    a,b = np.linalg.lstsq(np.column_stack([v,np.ones(len(v))]),y,rcond=None)[0]
    err = (a*p+b-eff@[2.,-3.])**2
    for r in rows:
        r.update(affine=err.mean(),affine_rare=err[eff[:,1]>0].mean())
    return rows


def summary():
    d = read('replicate')
    # One local update versus the calibrated baseline is the primary comparison.
    res = []
    ids = np.random.default_rng(891).integers(32,size=(10000,32))
    for (name,limit,flag),g in d.groupby(['policy','limit','guard']):
        stats = dict(policy=name,limit=limit,guard=flag,off=(g.steps==0).sum())
        for metric,base in [('risk','affine'),('rare','affine_rare')]:
            gain = g[base]-g[metric]
            block = gain.groupby(g.seed).mean().to_numpy()
            lo,hi = np.percentile(block[ids].mean(1),[2.5,97.5])
            stats.update({base:g[base].mean(),metric:g[metric].mean(),
                          metric+'_gain':gain.mean(),metric+'_lo':lo,metric+'_hi':hi})
        res.append(stats)
    write('replicate_summary.tsv',res)


if __name__=='__main__':
    write('replicate.tsv',[r for s in range(9801,9833) for k in (1,3,5,10) for r in one(s,k)])
    summary()
