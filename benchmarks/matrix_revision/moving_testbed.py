"""Re-use the exact previous generator and explicitly add two equal-profile cases."""
from routing_testbed import GRID, ANCHORS, LINKS, CASES, data, kernel
from routing import route
from moving import reroute
from shoulder_bumps import save
import numpy as np


def sample(seed,case):
    if case not in ("joint_shift","opposed"):
        return data(seed,case)
    rng = np.random.default_rng(seed)
    x = rng.uniform(-4.,5.,1024)
    centers = np.array([.6,1.8]) if case=="joint_shift" else np.array([0.,.4])
    weights = kernel(x,centers)*[12.,1.]
    b = np.array([[1.,0.],[1.,0.]])
    mu = weights @ b
    y = mu[:512]+rng.normal(0.,.08,(512,2))
    return x[:512], y, b, x[512:], mu[512:], weights[512:,1]


def compare(case, seeds):
    x,y,b,xt,mu,weak = (np.stack(v) for v in zip(*(sample(s,case) for s in seeds)))
    h, ht = kernel(x,GRID), kernel(xt,GRID)
    first = route(h,y,b,LINKS)
    for name, adj in (("uniform",None),("static",None),("moving",np.ones((2,2)))):
        p = first if name=="uniform" else reroute(h,y,b,LINKS,GRID,ANCHORS,first,adj)
        f = ht @ p
        mse = ((f @ b - mu)**2).mean((1,2))
        wmse = ((f[:,:,1]-weak)**2).mean(1)
        for i,seed in enumerate(seeds):
            yield dict(seed=seed,case=case,rule=name,mse=mse[i],weak_mse=wmse[i],
                       weak_mass=p[i,:,1].sum())


if __name__=="__main__":
    save("moving_run.tsv",(row for c in (*CASES,"joint_shift","opposed")
                            for row in compare(c,range(1001,1031))))
