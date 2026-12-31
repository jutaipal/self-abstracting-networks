"""Synthetic inverse graph-writing test. Numpy only. No biological data."""
import itertools
import numpy as np

NOISE = .05
BAR = 4.0
KINDS = ('shared', 'local', 'offset', 'no_pair', 'weak', 'no_overlap')
SCOPES = (-1, 0, 1)
# Fixed generator. A nonempty state modifies both numerator and denominator.
# The two readout alternatives modify only the measurement.
def menu(n):
    return [(i,j,c) for i,j in itertools.combinations(range(n),2) for c in SCOPES] + [
        (-1,-1,0),(-1,-1,1)]


def problem(seed, n, kind, empty=False):
    rng = np.random.default_rng(seed)
    i,j = sorted(rng.choice(n,2,replace=False).tolist())
    h = int(rng.integers(2))
    scope = -1 if kind == 'shared' else h
    grid_strength = rng.uniform(.35,1.35) if kind != 'weak' else .075
    offset = rng.choice([-1,1])*rng.uniform(.065,.17)
    truth = ((-1,-1,h) if kind == 'offset' else
             None if kind == 'no_pair' else (i,j,scope))
    parts = []
    for size,high in ((48,1.),(24,1.),(256,2.)):
        c = np.arange(size)%2
        x = np.exp(rng.uniform(-2,high,(size,n)))
        if kind == 'no_overlap' and high == 1:
            x *= np.arange(n)[None,:] == rng.integers(0,n,size)[:,None]
        s = x.sum(1)
        joint = (grid_strength*x[:,i]*x[:,j]*((scope == -1)|(c == scope))
                 if kind not in ('offset','no_pair') else np.zeros(size))
        # Independent of the compiler below.
        target = (1. if empty else s+2*joint)/(1+s+joint)
        if kind == 'offset':
            target += offset*(c==h)
        obs = target + rng.normal(0,NOISE,size)
        parts.append((x,c,obs if size!=256 else target))
    return truth,parts


class Writer:
    """Each edit describes a graph and exposes one trainable number.
    The common singleton scales are already calibrated for this experiment.
    """
    def __init__(self,n,empty):
        self.actions = menu(n)
        self.i,self.j,self.scope = np.asarray(self.actions).T
        self.offset = self.i<0
        self.empty = empty
        self.grid = np.where(self.offset[:,None], np.linspace(-.24,.24,17),
                              np.linspace(0,1.6,17))

    def compile(self,x,c):
        s = x.sum(1)
        y0 = (1. if self.empty else s)/(1+s)
        allowed = ((self.scope[:,None] == -1) | (self.scope[:,None] == c))
        ratio = (x[:,self.i]*x[:,self.j]).T/(1+s)
        # An edit has a rational effect p(t)-p(0) = u*t/(1+v*t).
        v = np.where(self.offset[:,None],0.,ratio*allowed)
        u = np.where(self.offset[:,None],allowed,((0 if self.empty else 2)-y0)*v)
        return y0,u,v,allowed

    @staticmethod
    def delta(u,v,t):
        return u*t/(1+v*t)

    def fit(self,train):
        x,c,y = train
        y0,u,v,_ = self.compile(x,c)
        effects = self.delta(u[:,None,:],v[:,None,:],self.grid[:,:,None])
        costs = np.sum(((y-y0)-effects)**2,axis=-1)
        idx = np.argmin(costs,axis=1)
        return self.grid[np.arange(len(idx)),idx]

    def gain(self,part,params):
        x,c,y = part
        y0,u,v,_ = self.compile(x,c)
        r = y-y0
        e = r-self.delta(u,v,params[:,None])
        return (r@r-(e**2).sum(1))/(2*NOISE**2*np.log(2))

    def test_errors(self,part,params):
        x,c,target = part
        y0,u,v,_ = self.compile(x,c)
        pred = y0+self.delta(u,v,params[:,None])
        return np.vstack((pred-target,y0-target))


def evidence(g,train):
    """No per-edit fit. Only 48 training observations feed the descriptors."""
    x,c,y = train
    p,u,v,active = g.compile(x,c)
    r = (y-p)/NOISE
    def alignment(d):
        numerator = d@r
        length = np.sqrt(np.sum(d*d,axis=1))
        z = numerator/np.maximum(length,1e-12)
        return np.where(g.offset,np.abs(z),np.maximum(0,z))
    z = alignment(u)
    # Finite response at unit pair weight (or an offset template).
    f = g.delta(u,v,1.)
    b = alignment(f)
    norm = np.sqrt(np.sum(f*f,axis=1))
    normalized = f/np.maximum(norm[:,None],1e-12)
    within = np.sum(active*r,axis=1)/np.sqrt(active.sum(1))
    within = np.where(g.offset,np.abs(within),np.sign((0 if g.empty else 2)-p[0])*within)
    centered = f - (f.sum(1)/active.sum(1))[:,None]*active
    centered[g.offset] = 0.
    pattern = alignment(centered)
    scope = (g.scope == -1).astype(float)
    offset = g.offset.astype(float)
    max_r = np.sqrt(r@r)
    features = dict(tangent=z,tangent_sq=z*z,finite=b,finite_sq=b*b,
                    tangent_match=z/max(max_r,1e-12),finite_match=b/max(max_r,1e-12),
                    tangent_share=z*z/max(max_r**2,1e-12),
                    finite_share=b*b/max(max_r**2,1e-12),
                    mean_direction=within,pattern=pattern,pattern_sq=pattern**2,
                    peak=np.max(abs(normalized),axis=1),size=norm,
                    shared=scope,readout=offset,offset_finite=offset*b,
                    shared_finite=scope*b,pattern_finite=pattern*b,
                    mean_pattern=within*pattern,curvature=b-z)
    X = np.column_stack(list(features.values()))
    return list(features), X, z, b
