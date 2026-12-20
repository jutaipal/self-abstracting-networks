"""Synthetic profiles with independent train/test rows. No feature labels for fitting."""
import csv
from pathlib import Path
import numpy as np
from routing import route, statistics

GRID = np.arange(-10,17)*.2
ANCHORS = np.array([0.,1.2])
LINKS = np.abs(GRID[:,None]-ANCHORS) <= 1.00001
METHODS = ("anchors","peak","global","local","collapsed")
# Lists of (location, amplitude) for two latent parent contributions.
CASES = {
    "shoulder": ([(0.,12.)],[(1.2,1.)]),
    "polish": ([(.2,12.)],[(1.4,1.)]),
    "split": ([(-.6,8.),(.4,4.)],[(1.2,1.)]),
    "merge": ([(.6,12.)],[(.6,1.)]),
    "offgrid": ([(-.53,8.),(.37,4.)],[(1.33,1.)]),
    "equal": ([(0.,12.)],[(1.2,1.)]),
    "wrong": ([(0.,12.)],[(1.2,1.)]),
    "null": ([(.2,12.)],[(1.2,0.)]),
    "permuted": ([(0.,12.)],[(1.2,1.)]),
}


def kernel(x, centres):
    return np.exp(-.5*(x[...,None]-centres)**2)


def data(seed, case, n=512):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-4.,5.,2*n)
    b = np.array([[1.,0.],[.8,.6]])
    if case == "equal":
        b[1] = b[0]
    latent = np.stack([sum(amp*kernel(x,np.array([loc]))[:,0] for loc,amp in atoms)
                       for atoms in CASES[case]],axis=1)
    mu = latent @ b
    y = mu[:n]+rng.normal(0.,.08,(n,2))
    if case == "permuted":
        y = rng.permutation(y,axis=0)
    if case == "wrong":
        b[0] = np.array([np.cos(.05),np.sin(.05)])
    return x[:n], y, b, x[n:], mu[n:], latent[n:,1]


def models(x,y,b,steps=1200):
    h = kernel(x,GRID)
    g, _, c = statistics(h,y,b)
    # Match each parent's response to a single peak, then refit amplitudes.
    evidence = c/np.sqrt(np.diagonal(g,axis1=-2,axis2=-1)[...,None])
    peak = np.where(LINKS,evidence,-np.inf).argmax(-2)
    loc = np.isclose(GRID[:,None],ANCHORS)
    masks = dict(anchors=loc, peak=np.arange(len(GRID))[:,None]==peak[...,None,:],
                 global_mask=np.ones_like(LINKS), local=LINKS)
    for name, mask in masks.items():
        p = route(h,y,b,mask,steps=steps)
        yield ("global" if name=="global_mask" else name), GRID, p
    # Collapse the local mixture to its mean position before applying the
    # Gaussian nonlinearity. Refit the two amplitudes on the same observations.
    mass = p.sum(-2)
    centres = np.divide((GRID[:,None]*p).sum(-2),mass,
                        out=np.broadcast_to(ANCHORS,mass.shape).copy(),where=mass>0)
    yield "collapsed",centres[...,None,:],route(kernel(x,centres[...,None,:]),y,b,
                                                np.eye(2),steps=steps)


def run(seeds,case,steps=1200):
    x,y,b,xt,mu,weak = (np.stack(v) for v in zip(*(data(s,case) for s in seeds)))
    for name, centres, p in models(x,y,b,steps):
        fitted = kernel(xt,centres) @ p
        mse = ((fitted @ b - mu)**2).mean((1,2))
        wmse = ((fitted[:,:,1]-weak)**2).mean(1)
        for i,seed in enumerate(seeds):
            where = GRID if centres.ndim==1 else centres[i,0]
            yield (dict(case=case,seed=seed,rule=name,mse=mse[i],weak_mse=wmse[i],
                        weak_power=np.mean(weak[i]**2),weak_mass=p[i,:,1].sum(),
                        strong_top=where[p[i,:,0].argmax()], weak_top=where[p[i,:,1].argmax()]),
                   where, p[i])


if __name__ == "__main__":
    with Path("routing_run.tsv").open("x",newline="") as f, Path("local_weights.tsv").open("x",newline="") as g:
        writer = None
        dump = csv.writer(g,delimiter="\t",lineterminator="\n")
        dump.writerow(["case","seed","parent",*np.round(GRID,2)])
        for case in CASES:
            for row, _, p in run(range(961,991),case):
                if writer is None:
                    writer = csv.DictWriter(f,row.keys(),delimiter="\t",lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                if row["rule"] == "local":
                    for j in range(2):
                        dump.writerow([case,row["seed"],j,*p[:,j]])
            print(case,flush=True)
