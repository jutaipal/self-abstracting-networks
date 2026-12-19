"""Exact quadrature check of Gaussian truncation and non-Gaussian replay."""
import numpy as np
from itertools import product
from compress import factor,reduce,components
from fit_field import predict

rng=np.random.default_rng(907)
D=4
q=np.array(list(product(range(3),repeat=D)))
z=np.array([-np.sqrt(3),0,np.sqrt(3)])[q]
w=np.prod(np.array([1,4,1])[q]/6,1)
A=rng.normal(size=(D,D))
C=A@A.T+np.eye(D)
x=z@np.linalg.cholesky(C).T
B=rng.normal(size=(D,D))
B=(B+B.T)/2
v,W=factor(B,C)
np.testing.assert_allclose(W.T@C@W,np.eye(D),atol=1e-12)
truth=np.sum(x*(x@B),1)
for rank in range(D+1):
    pred=np.trace(B@C)+((x@W[:,:rank])**2-1)@v[:rank]
    np.testing.assert_allclose(w@((truth-pred)**2),2*(v[rank:]**2).sum(),atol=1e-11)
# Changing units and coordinates leaves the signed spectrum unchanged.
T=rng.normal(size=(D,D))
R=np.linalg.inv(T)
v2,_=factor(R@B@R.T,T.T@C@T)
np.testing.assert_allclose(v2,v,atol=1e-10)
# All modes replay exactly, even for skewed data with a shifted mean.
a=rng.exponential(size=(512,211))
b=rng.normal(size=1028)
p=reduce(a[:300],b)
np.testing.assert_allclose(components(a[300:],p).sum(1),
                           predict(a[300:],'spatial',b),rtol=0,atol=1e-10)
print('PASS exact fourth moments, change of coordinates and non-Gaussian replay')
