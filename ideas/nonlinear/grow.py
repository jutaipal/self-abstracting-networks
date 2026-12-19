"""Add one rank-one bend at a time and refit earlier bends jointly."""
import numpy as np
from core import axes, predict
from edit import knots, polish


def next_axis(x, residual):
    residual = residual-residual.mean()
    # Centering the residual removes the diagonal correction for a Gaussian score.
    moment = (x.T*residual) @ x / len(x)
    return axes(moment)[1][:,0]


def path(train_set, valid, start=None, limit=10, steps=36, pen=1.):
    """Expand based on training residuals. Validation only ranks resulting models."""
    x,y = train_set
    if start is None:
        xc = np.column_stack((x,np.ones(len(x))))
        residual = y - xc @ np.linalg.lstsq(xc,y,rcond=None)[0]
        z,t = np.zeros((x.shape[1],0)),np.zeros(0)
    else:
        z = start
        t = knots(train_set,z)
    for k in range(max(1,z.shape[1]),limit+1):
        if z.shape[1]<k:
            v = next_axis(x,residual)[:,None]
            b = knots((x,residual),v)
            z,t = np.column_stack((z,v)),np.r_[t,b]
        # A zero-output placeholder suffices because polish solves the readout.
        model = (z,-t,np.zeros(k),np.zeros(x.shape[1]),np.zeros(1))
        net,nit = polish(train_set,model,steps=steps,pen=pen)
        z,t = net[0], -net[1]
        residual = y-predict(x,net)
        loss = np.mean((predict(valid[0],net)-valid[1])**2)
        yield loss,net,nit
