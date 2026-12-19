"""Solve the rank-one ReLU feedback loop in sleep.py with a sort and two prefix sums."""
import time
from pathlib import Path
import numpy as np
import deep
import sleep as sl
from run import write


def prefixes(z,pars):
    u,m,cap = pars
    if np.any(u<0) or not np.isfinite(z).all() or cap<=0:
        raise ValueError("Requires finite drives, positive cap and nonnegative mode")
    take = u>0
    u = u[take]
    z = z[:,take]
    order = np.argsort(-z/u,axis=1)
    def sums(x):
        return np.column_stack([np.zeros(len(z)),np.cumsum(x,axis=1)])
    a = sums(u[order]**2)
    b = sums(np.take_along_axis(z*u,order,axis=1))-m
    return a,b,cap


def settle(table,gain,start=None):
    """Limit of scalar, nondecreasing, capped feedback. Includes the unstable-root case."""
    if gain<0:
        raise ValueError("Negative gains do not give a nondecreasing return map")
    a,b,limit = table
    d = 1-gain*a
    c = gain*b
    values = np.divide(c,d,out=np.zeros_like(c),where=d!=0)
    lo = np.max(np.where(d>0,values,-np.inf),axis=1)
    if np.all(d>0):
        return np.clip(lo,-limit,limit)
    hi = np.min(np.where(d<0,values,np.inf),axis=1)
    possible = (lo<=hi) & ~np.any((d==0)&(c>0),axis=1)
    x = np.zeros(len(lo)) if start is None else np.broadcast_to(start,lo.shape)
    if np.any(abs(x)>limit):
        raise ValueError("Initial shift must lie inside the cap")
    # Strictly increasing residual past hi sends the iteration to the upper cap.
    root = np.where(possible & (x<hi),lo,limit)
    on_line = np.any((d==0)&(c==0),axis=1)
    keep = possible & ((x==hi) | (on_line & (x>=lo) & (x<=hi)))
    return np.clip(np.where(keep,x,root),-limit,limit)


def trial(seed,scale):
    x,y,xx,yy,_,tx,eff = deep.challenge(seed,scale)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    pars = sl.parameters(xx,net)
    z = xx@net[0][0]+net[0][1]
    zt = tx@net[0][0]+net[0][1]
    t0 = time.perf_counter()
    table = prefixes(z,pars)
    fast = settle(table,.5)
    t1 = time.perf_counter()
    wake,_ = sl.run_mode(z,pars,.5,48,True)
    t2 = time.perf_counter()
    st = settle(prefixes(zt,pars),.5)
    ht,pt = sl.finish(zt,pars,st,net)
    rows = []
    for gain in (.5,.9,1.1,1.5):
        exact = settle(table,gain,fast)
        step,_ = sl.run_mode(z,pars,gain,1,True,exact)
        finite,_ = sl.run_mode(z,pars,gain,64,True,wake)
        def prediction(shift):
            hs,ps = sl.finish(z,pars,shift,net)
            v,b = deep.ridge_residual(hs,yy-ps)
            return pt+ht@v+b
        p,p64 = prediction(exact),prediction(finite)
        diff = abs(finite-exact)/pars[2]
        rare = eff[:,1]>0
        rows.append(dict(seed=seed,scale=scale,gain=gain,wake_gap=max(abs(wake-fast)),
                         residual=max(abs(step-exact)),shift_gap=max(diff),
                         unfinished=np.mean(diff>1e-6),mse64=deep.metrics(p64,eff)['risk'],
                         mse=deep.metrics(p,eff)['risk'],
                         rare=np.mean((p[rare]-eff[rare]@[2.,-3.])**2),
                         prediction_gap=max(abs(p64-p)),sort_s=t1-t0,iter_s=t2-t1))
    return rows


if __name__=='__main__':
    write('settle.tsv',[row for s in range(9951,9963) for k in (1,3,5,10)
                        for row in trial(s,k)])
