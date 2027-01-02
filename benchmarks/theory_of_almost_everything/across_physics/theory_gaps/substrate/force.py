"""Reproduce the radial split with simple baselines and fixed physical windows."""
import json
from pathlib import Path
import sys
import numpy as np


def field(L, kind):
    k = 2*np.pi*np.fft.fftfreq(L)
    a = 2*(1-np.cos(k))
    eigen = a[:,None,None]+a[None,:,None]+a[None,None,:]
    # Point source and zero mode removed in every world.
    # The screened case adds an onsite sink. The anisotropic case still has
    # exactly conservative nearest-neighbour fluxes on a cubic graph.
    if kind == 'screened':
        eigen += 0.25
    if kind == 'anisotropic':
        eigen += 3*a[:,None,None]
    eigen[0,0,0] = np.inf
    phi = np.fft.ifftn(1/eigen).real
    return phi - phi[L//2,L//2,L//2]


def score(L, kind):
    phi = field(L,kind)
    xyz = np.indices((10,10,10)).reshape(3,-1).T
    dist = np.linalg.norm(xyz,axis=1)
    xyz = xyz[(dist>=2)&(dist<=9.5)]
    r = np.linalg.norm(xyz,axis=1)
    components = np.array([0.5*(phi[tuple((xyz+v).T)]-phi[tuple((xyz-v).T)])
                           for v in np.eye(3,dtype=int)])
    y = np.linalg.norm(components,axis=0)
    dev = r <= 6.5
    test = ~dev
    def fit(mask):
        return np.polyfit(np.log(r[mask]),np.log(y[mask]),1)
    def metrics(pred):
        err = np.sum((y[test]-pred[test])**2)
        return dict(R2=float(1-err/np.sum((y[test]-np.mean(y[test]))**2)),
                    RMSE=float(np.sqrt(err/test.sum())))
    def least_squares(*cols):
        X = np.stack(cols,axis=1)
        w = np.linalg.lstsq(X[dev],y[dev],rcond=None)[0]
        return dict(coeff=w.tolist(),**metrics(X@w))
    slope, intercept = fit(dev)
    F = lambda x: float(y[np.all(xyz==x,axis=1)][0])
    return dict(n_dev=int(dev.sum()), n_test=int(test.sum()),
                dev_slope=float(slope), test_slope_description=float(fit(test)[0]),
                F3_axis_x=F([3,0,0]), F3_axis_z=F([0,0,3]),
                power=metrics(np.exp(intercept)*r**slope),
                inverse_square=least_squares(r**-2),
                inverse_square_and_linear=least_squares(r**-2,r),
                fixed_inverse_square=metrics(1/(4*np.pi*r*r)),
                gemini_leading_term=metrics((2/23)/r**2),
                continuum_with_neutralizer=metrics(1/(4*np.pi*r*r)-r/(3*L**3)))


if __name__=='__main__':
    out = {f'{L}_{kind}':score(L,kind) for L,kind in
           [(24,'standard'),(48,'standard'),(96,'standard'),
            (48,'screened'),(48,'anisotropic')]}
    assert round(out['24_standard']['dev_slope'],3)==-2.159
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n')
