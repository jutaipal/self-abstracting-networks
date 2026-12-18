"""Use a nonuniform reference measure to separate linearly independent effects."""
import numpy as np
from spectrum import Pooled,walsh

def orthogonal(p):
    # The first column remains the constant one after triangular whitening.
    H=np.column_stack([walsh(e) for e in np.eye(4)])
    L=np.linalg.cholesky(H.T@(p[:,None]*H))
    return np.linalg.solve(L,H.T).T

def tensor(v,U):
    a=v.copy()
    for _ in range((len(v).bit_length()-1)//2):
        a=(U@a.reshape(-1,4).T).ravel()
    return a

class Adapted(Pooled):
    def __init__(self,x,k,tilt,p):
        super().__init__(x,k,tilt)
        self.U=orthogonal(p)
    def lut(self,b):
        a=np.zeros(self.D)
        a[self.D//4:]=b
        return np.concatenate([tensor(a[::4**i],self.U) for i in range(self.k)])
    def dual(self,s):
        a=np.zeros(self.D)
        p=0
        for i in range(self.k):
            size=self.D//4**i
            a[::4**i]+=tensor(s[p:p+size],self.U.T)
            p+=size
        return a[self.D//4:]
    def rc(self,b):
        raise ValueError('Empirical product measure need not be strand symmetric')
