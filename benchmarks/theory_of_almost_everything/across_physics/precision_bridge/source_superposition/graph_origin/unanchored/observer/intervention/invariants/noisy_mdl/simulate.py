"""Independent source. No code from the discovery module."""
import sys
import numpy as np
from data import ROOT,SEEDS,PAIRS


def mass(seed):
    if seed==76301:
        return np.array([1.,2.,5.,3.])
    return np.exp(np.random.default_rng(seed+930).uniform(-.85,.85,4))


def build(seed,part):
    m = mass(seed)
    test = part=="test"
    rng = np.random.default_rng([seed,{"fit":11,"select":12,"test":13}[part]])
    if test:
        ij = np.tile([0,2],(256,1))
    else:
        ij = np.repeat(np.array(PAIRS),96 if part=="fit" else 48,axis=0)
        rng.shuffle(ij)
    i,j = ij.T
    length = len(i)
    if test:
        x = rng.uniform(-2.8,2.8,(length,4,3))+[.7,-.3,.4]
    else:
        x = rng.normal(size=(length,4,3))
    # Chosen before contact, independent of velocities and exits.
    geom = rng.normal(size=(length,2,3))
    geom /= np.linalg.norm(geom,axis=2,keepdims=True)
    normal = geom[:,seed%2]
    a,b = x[np.arange(length)[:,None],ij].transpose(1,0,2)
    ma,mb = m[i,None],m[j,None]
    def collide(e):
        if test:
            # Independent centre-frame implementation at previously unseen pair.
            cm = (ma*a+mb*b)/(ma+mb)
            def bounce(v):
                z = v-cm
                return cm+z-(1+e)*np.einsum("ij,ij->i",z,normal)[:,None]*normal
            u,v = bounce(a),bounce(b)
        else:
            push = (1+e)*normal*((a-b)*normal).sum(axis=1,keepdims=True)/(1/ma+1/mb)
            u,v = a-push/ma,b+push/mb
        return np.stack((u,v),axis=1)
    elastic = collide(1.)
    # Synthetic nonseparable control. Preserve a different vector with an
    # A x C cross term. Solve directly for the second exit using a 3x3 matrix.
    u = elastic[:,0]
    total = (m[None,:,None]*x).sum(axis=1)+.6*np.cross(x[:,0],x[:,2])
    y = x.copy()
    y[np.arange(length),i] = u
    def value(z):
        y[np.arange(length),j] = z
        return (m[None,:,None]*y).sum(axis=1)+.6*np.cross(y[:,0],y[:,2])
    base = value(0.)
    mat = np.stack([value(e)-base for e in np.eye(3)],axis=2)
    v = np.linalg.solve(mat,(total-base)[:,:,None])[:,:,0]
    np.testing.assert_allclose(value(v),total,atol=1e-12)
    np.savez_compressed(ROOT/f"{part}{seed}.npz",ij=ij,incoming=x,geometry=geom,elastic=elastic,
        lossy=collide(.55),coupled=np.stack([u,v],axis=1),noise=rng.normal(size=(length,6,3)))


if __name__=="__main__":
    if sys.argv[1:] not in (["develop"],["test"]):
        raise SystemExit("choose develop or test")
    for seed in SEEDS:
        for part in (("test",) if sys.argv[1]=="test" else ("fit","select")):
            build(seed,part)
