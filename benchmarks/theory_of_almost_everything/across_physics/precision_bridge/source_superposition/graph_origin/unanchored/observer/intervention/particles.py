"""Generator isolated from the designer. Particle units n = m = k_B = 1."""
from itertools import product
import numpy as np
from bench import N,NORMALS,PAIRS,TRAIN,save

CUBE = np.array(list(product((-1.,1.),repeat=3)))
# Case numbers are arbitrary and carry no ordering information.
CASES = CUBE[np.random.default_rng(75780).permutation(8)]


def counts(signs):
    pairs = np.column_stack([CUBE[:,a]*CUBE[:,b] for a,b in PAIRS])
    assigned = N*(1+.25*pairs@signs)/8
    assert np.all(assigned>=0) and assigned.sum()==N and np.all(assigned==assigned.astype(int))
    return assigned.astype(int)


def sample(rng,signs):
    return rng.permutation(np.repeat(CUBE,counts(signs),axis=0))


def flux(v,directions):
    # Sum both incoming streams across a virtual plane. Each particle
    # contributes |normal speed| times normal momentum magnitude.
    n = np.array(directions,dtype=float)
    velocities = v-v.mean(axis=0)
    speed = velocities@n.T/np.linalg.norm(n,axis=1)
    return np.mean(np.abs(speed)**2,axis=0)


def scatter(v,rng):
    a,b = rng.permutation(v).reshape(2,-1,3)
    center = (a+b)/2
    radius = np.linalg.norm(a-b,axis=1,keepdims=True)/2
    u = rng.standard_normal(a.shape)
    h = radius*u/np.linalg.norm(u,axis=1,keepdims=True)
    return np.concatenate([center+h,center-h])


if __name__=="__main__":
    rng = np.random.default_rng(75781)
    data = []
    for i,s in enumerate(CASES):
        v = sample(rng,s)
        for j,y in zip(TRAIN,flux(v,[NORMALS[k] for k in TRAIN])):
            data.append(dict(case=i,sensor=j,pressure=float(y)))
    save("calibration.tsv",data)
