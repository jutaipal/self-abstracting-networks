"""Exploratory depth sensitivity. Aggregate the same paired trials."""
import numpy as np
from routing_testbed import data, kernel, GRID, LINKS
from routing import route
from shoulder_bumps import save


def depths(case):
    x,y,b,xt,mu,weak=(np.stack(v) for v in zip(*(data(s,case) for s in range(961,991))))
    h=kernel(x,GRID)
    for n in (1,8,32,128,512,1200,4800):
        p=route(h,y,b,LINKS,steps=n)
        scores=kernel(xt,GRID) @ p
        left=p[:,GRID<=-.4,0].max(1)
        right=p[:,GRID>=.2,0].max(1)
        valley=p[:,GRID==0,0].ravel()
        split=(np.minimum(left,right)>np.maximum(valley,.05))
        top=GRID[p.argmax(1)]
        yield dict(case=case,steps=n,mse=np.mean((scores @ b-mu)**2),
                   weak_mse=np.mean((scores[:,:,1]-weak)**2),
                   weak_mass=p[:,:,1].sum(1).mean(),two_lobes=split.sum(),
                   weak_top_ge_point8=np.sum(top[:,1]>=.8),
                   shared_top=np.sum((top[:,0]==top[:,1]) & (p.sum(1).min(1)>.05)))


if __name__=="__main__":
    save("depth.tsv",(r for c in ("shoulder","split","merge","polish") for r in depths(c)))
