import numpy as np
from fit import fit
if __name__=='__main__':
    x=np.load('x.npy')
    y=np.load('y.npy').astype(float)
    p=fit(x,y,8,'adapted',parity=False,adapt=True)
    fit(x,y-np.load('pos.npy'),8,'correction',parity=False,adapt=True)
    fit(x,y-p,6,'gradient',tilt=True,parity=False,adapt=True)
