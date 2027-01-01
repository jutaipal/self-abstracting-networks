"""Blind splits for a small cell-replacement experiment."""
from hashlib import sha256
import numpy as np

SEEDS = tuple(range(73101,73109))
D = 20
WORLDS = ('masked','dense','shuffle')
SIZES = dict(warm=256, d0=1024, e0=384, v0=512, d1=1024, e1=384, v1=512,
             calibration=384, iid=1024, shift=1536)


def key(seed):
    return np.random.default_rng([59,seed]).permutation(D)


def truth(seed):
    p = key(seed)
    return [tuple(sorted(int(p[t]) for t in s)) for s in ((2,3),(4,5),(2,3,6),(4,5,7))]


def signal(x,seed,world):
    z = x[:,key(seed)]
    if world=='shuffle':
        return np.zeros(len(x))
    if world=='dense':
        w = np.random.default_rng([seed,19]).normal(size=(D,9))/np.sqrt(D)
        return np.tanh(z@w).sum(1)
    a,b = z[:,2]*z[:,3],z[:,4]*z[:,5]
    return (1.45*z[:,0]-.95*z[:,1] + a*(1.90+1.25*z[:,6])
            + b*(1.55-.95*z[:,7]))


def splits(seed,world,include_test=False):
    assert world in WORLDS
    used,out = set(),{}
    p = key(seed)
    for i,(name,n) in enumerate(SIZES.items()):
        if not include_test and name in ('iid','shift'):
            break
        rng = np.random.default_rng([seed,i,301])
        shift = name=='shift'
        keep = []
        while len(keep)<n:
            z = rng.choice([-1.,1.],(2*n,D))
            signs = np.where(rng.random((2*n,2)) < (.8 if shift else .15),-1,1)
            z[:,8:10] = z[:,2:4]*signs
            z[:,10] = np.where(rng.random(2*n)<(.35 if shift else .12),1,-1)
            x = np.empty_like(z)
            x[:,p] = z
            codes = np.packbits(x>0,axis=1)
            for j,data in enumerate(codes):
                signature = data.tobytes()
                if signature not in used:
                    keep.append(x[j])
                    used.add(signature)
                    if len(keep)==n:
                        break
        x = np.stack(keep)
        rare = x[:,p[10]]>0
        err = np.where(rare,2.1,.42)*rng.normal(size=n)
        y = signal(x,seed,'masked' if world=='shuffle' else world)+err
        if world=='shuffle':
            for mask in (rare,~rare):
                y[mask] = rng.permutation(y[mask])
        out[name] = (x,y)
    assert len(used)==sum(len(y) for x,y in out.values())
    return out


def fingerprint(data):
    return {k:sha256(x.tobytes()+y.tobytes()).hexdigest() for k,(x,y) in data.items()}
