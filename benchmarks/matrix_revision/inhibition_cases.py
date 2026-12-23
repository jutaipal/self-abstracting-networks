"""Disjoint synthetic tasks for learning the update rule and evaluating it."""
import numpy as np
from inhibition import components

# dominant centre, weak centre, amplitudes, signature cosine, omitted component
CASES = {
    "toward": (.32,1.,12.,1.,.98,0.),
    "away": (-.32,1.,12.,1.,.98,0.),
    "weak_moves": (0.,1.45,12.,1.,.98,0.),
    "accurate": (0.,1.,12.,1.,.98,0.),
    "equal": (.32,1.,12.,1.,1.,0.),
    "omitted": (0.,1.,12.,1.,.98,5.),
    "null": (.32,1.,12.,0.,.98,0.),
    "permuted": (.32,1.,12.,1.,.98,0.),
    "separate": (.32,1.,12.,1.,.4,0.),
    "swapped": (.32,1.,12.,1.,.98,0.),
}


def task(seed,case,n):
    rng = np.random.default_rng(seed)
    if case == "learn":
        u,v = rng.uniform(-.4,.4),rng.uniform(.65,1.35)
        c,e = rng.uniform(6.,15.),rng.uniform(.4,2.)
        rho = rng.uniform(.45,1.)
        other = 0.
    else:
        u,v,c,e,rho,other = CASES[case]
    x = rng.uniform(-4.,5.,(1,2*n))
    b = np.array([[[1.,0.],[rho,np.sqrt(1.-rho*rho)]]])
    parts = components(x,b,np.array([[u,v]]),np.array([[c,e]]))[0]
    mu = parts.sum(1)+other*np.exp(-.5*(x.T-.70)**2)*b[0,0]
    y = mu+rng.normal(0.,.12,mu.shape)
    if case == "permuted":
        y[:n] = rng.permutation(y[:n])
    return x[0], y, b[0], mu, parts[:,1]


def batch(seeds,case,n=192):
    z = tuple(np.stack(v) for v in zip(*(task(s,case,n) for s in seeds)))
    x,y,b,mu,weak = z
    # "swapped" changes only starting strengths in the evaluation script.
    return x[:,:n], y[:,:n], b, x[:,n:], y[:,n:], mu[:,n:], weak[:,n:]
