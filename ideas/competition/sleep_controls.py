"""Compare alternative explanations for the apparent rare-case gain on fresh seeds."""
import numpy as np
import deep
import sleep as sl
from run import write


def one(seed,scale):
    x,y,xx,yy,vx,tx,eff = deep.challenge(seed,scale)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    pars = sl.parameters(xx,net)
    z,zv,zt = (a@net[0][0]+net[0][1] for a in (xx,vx,tx))

    def wake(z):
        state,_ = sl.run_mode(z,pars,.5,48,True)
        return sl.finish(z,pars,state,net)
    hw,pw = wake(z)
    hv,pv = wake(zv)
    ht,pt = wake(zt)
    rows = []

    def measure(name,v,b):
        raw = pt+ht@v+b
        validation = pv+hv@v+b
        a,c = np.linalg.lstsq(np.column_stack((validation,np.ones(len(y)))),y,rcond=None)[0]
        for calibrated,p in [(0,raw),(1,a*raw+c)]:
            err = (p-eff@[2.,-3.])**2
            rows.append(dict(seed=seed,scale=scale,method=name,calibrated=calibrated,
                             rare=err[eff[:,1]>0].mean(),**deep.metrics(p,eff)))

    v,b = deep.ridge_residual(hw,yy-pw)
    measure('wake',v,b)
    # Repeat the least frequent labelled class once. Uses the known exception class.
    labels,counts = np.unique(yy,return_counts=True)
    ids = np.r_[np.arange(len(yy)),np.where(yy==labels[counts.argmin()])[0]]
    measure('weighted',*deep.ridge_residual(hw[ids],(yy-pw)[ids]))
    # Keep waking feedback unchanged. Change only the replay axis or its gain.
    u = np.random.default_rng(seed+12000).permutation(pars[0])
    common = np.maximum(z,0.)@u
    null = (u,common.mean(),max(1e-9,3*common.std()))
    for name,axis,gain in [('subcritical',pars,.9),('release',pars,1.5),('shuffled',null,1.5)]:
        state,_ = sl.run_mode(z,axis,.5,48,True)
        state,_ = sl.run_mode(z,axis,gain,64,True,state)
        hs,ps = sl.finish(z,axis,state,net)
        measure(name,*deep.ridge_residual(hs,yy-ps))
    return rows


if __name__=='__main__':
    write('sleep_controls.tsv',[r for seed in range(10001,10017)
                                 for scale in (1,3,5,10) for r in one(seed,scale)])
