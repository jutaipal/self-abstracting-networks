"""Controlled gain release in a rank-one return mode. Synthetic offline replay only."""
import numpy as np
import deep
from run import write

WAKE = .5
GAINS = (0.,.5,.9,1.1,1.5)


def parameters(xx,net):
    h,_ = deep.forward(xx,net)
    _,links = deep.pair_stats(h)
    u = np.linalg.svd(np.maximum(links[0,3],0.),full_matrices=False)[0][:,0]
    if u.sum()<0:
        u = -u
    common = h[0]@u
    return u,common.mean(),max(1e-9,3*common.std())


def run_mode(z,params,gain,steps,cap,start=None):
    u,mean,limit = params
    shift = np.zeros(len(z)) if start is None else start.copy()
    for i in range(steps):
        score = np.maximum(z+shift[:,None]*u,0.)@u-mean
        new = gain*score
        if cap:
            new = np.clip(new,-limit,limit)
        delta = np.max(abs(new-shift))/limit
        shift = new
    return shift,delta


def finish(z,params,shift,net):
    first = np.maximum(z+shift[:,None]*params[0],0.)
    hs,p = deep.forward(first,net[1:])
    return hs[-1],p


def one(job):
    seed,scale = job
    x,y,xx,yy,_,tx,eff = deep.challenge(seed,scale)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    params = parameters(xx,net)
    u,_,limit = params
    z,zt = (a@net[0][0]+net[0][1] for a in (xx,tx))
    wake,_ = run_mode(z,params,WAKE,48,True)
    test,_ = run_mode(zt,params,WAKE,48,True)
    hw,pw = finish(z,params,wake,net)
    ht,pt = finish(zt,params,test,net)
    rows = []
    for gain in GAINS:
        uncapped,delta = run_mode(z,params,gain,64,False,wake)
        sleeping,change = run_mode(z,params,gain,64,True,wake)
        restored,_ = run_mode(z,params,WAKE,48,True,sleeping)
        hs,ps = finish(z,params,sleeping,net)
        _,pr = finish(z,params,restored,net)
        stats = dict(seed=seed,scale=scale,gain=gain,
                     peak_ratio=np.max(abs(uncapped))/limit,delta=delta,
                     capped_delta=change,saturated=np.mean(abs(sleeping)>=limit),
                     restore_gap=np.max(abs(pr-pw)))
        # Sleep uses only training views. Test reads the waking equilibrium in every arm.
        def result(arm,p):
            rare = eff[:,1]>0
            rows.append(dict(**stats,arm=arm,**deep.metrics(p,eff),
                             rare=np.mean((p[rare]-eff[rare]@[2.,-3.])**2)))
        result('unchanged',pt)
        # Label-free copying into the waking output head.
        v,b = deep.ridge_residual(hw,ps-pw)
        result('copy',pt+ht@v+b)
        # Same replay labels and one supervised correction, fitted on sleep features.
        v,b = deep.ridge_residual(hs,yy-ps)
        result('replay',pt+ht@v+b)
        # Supervised teacher under temporary gain, then fit its output to waking features.
        a,c = deep.ridge_residual(hw,ps+hs@v+b-pw)
        result('transfer',pt+ht@a+c)
    return rows


if __name__=='__main__':
    write('sleep.tsv',[r for seed in range(9951,9963) for scale in (1,3,5,10)
                       for r in one((seed,scale))])
