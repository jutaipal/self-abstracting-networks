"""Construct and refit candidate ReLU networks on training examples only."""
import numpy as np
from scipy.optimize import minimize

from core import axes, canonical, curvature, phi, predict, readout


def knots(train_set, z):
    """Choose a bend for each axis by correlation after removing affine effects."""
    x,y = train_set
    q = np.linalg.qr(np.column_stack((x,np.ones(len(x)))))[0]
    p = x @ z
    grid = np.arange(-2., 2.01, .25)
    h = np.maximum(p[:,:,None]-grid, 0.).reshape(len(x),-1)
    h -= q @ (q.T @ h)
    corr = abs(y @ h) / np.maximum(np.linalg.norm(h,axis=0), 1e-12)
    return grid[corr.reshape(z.shape[1],-1).argmax(1)]


def polish(train_set, model, steps=60, pen=1.):
    """Variable projection. At every step solve the linear readout exactly."""
    x,y = train_set
    d,k = model[0].shape
    xc = np.column_stack((x,np.ones(len(x))))
    scale = np.linalg.norm(model[0],axis=0)
    start = np.vstack((model[0],model[1])) / np.maximum(scale,1e-10)
    yc = y-y.mean()

    def objective(params, get_model=False):
        theta = params.reshape(d+1,k)
        norm = np.maximum(np.linalg.norm(theta[:d],axis=0),1e-10)
        u = theta/norm
        h = np.maximum(xc @ u, 0.)
        f = np.column_stack((h,x))
        mean = f.mean(0)
        f -= mean
        coef = np.linalg.solve(f.T@f + pen*np.eye(k+d), f.T@yc)
        if get_model:
            return u[:-1],u[-1],coef[:k],coef[k:],np.array([y.mean()-mean@coef])
        err = f @ coef-yc
        loss = .5*(err@err+pen*(coef@coef))
        du = xc.T @ ((h>0)*err[:,None])*coef[:k]
        du[:d] -= u[:d]*(u*du).sum(0)
        return loss, (du/norm).ravel()

    result = minimize(objective,start.ravel(),jac=True,method='L-BFGS-B',
                      options={'maxiter':steps, 'ftol':1e-8})
    return objective(result.x,True),result.nit


def sources(train_set, net):
    x,y = train_set
    u,t,a = canonical(net)
    strength = a*phi(t)
    q = np.linalg.qr(np.column_stack((x,np.ones(len(x)))))[0]
    residual = y-q@(q.T@y)
    moment = (x.T*residual) @ x/len(x)
    return {'curvature':axes(curvature(net))[1],
            'unsigned':axes((u*abs(strength))@u.T)[1],
            'moment':axes(moment)[1],
            'prune':u[:,np.argsort(-abs(strength))]}
