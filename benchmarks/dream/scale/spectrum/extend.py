import numpy as np
from fit import fit,N
x=np.load('x.npy')
y=np.load('y.npy').astype(float)-np.load('pos.npy')-np.load('residual.npy')
fit(x,y,6,'position_slope',tilt=True)
