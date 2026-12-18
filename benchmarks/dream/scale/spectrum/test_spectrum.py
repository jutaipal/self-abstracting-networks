import numpy as np
from itertools import product
from spectrum import Pooled,walsh,solve
x=np.array(list(product(range(4),repeat=5)),dtype=np.uint8)
rng=np.random.default_rng(25)
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
assert np.array_equal(walsh(np.arange(4)),H@np.arange(4))
mat=[]
for tilt in [False,True]:
    op=Pooled(x,3,tilt)
    z=rng.normal(size=len(x))
    b=rng.normal(size=op.d)
    X=np.column_stack([op.forward(col) for col in np.eye(op.d)])
    np.testing.assert_allclose(X.T@X/len(x),np.eye(op.d),atol=1e-12)
    np.testing.assert_allclose(op.backward(z),X.T@z,atol=1e-11)
    np.testing.assert_allclose(op.forward(op.rc(b)),Pooled(3-x[:,::-1],3,tilt).forward(b),atol=1e-12)
    mat.append(X)
    # Check posterior algebra on a nonuniform subsample.
    ix=rng.choice(len(x),size=370,replace=False)
    f=Pooled(x[ix],3,tilt)
    tau=[np.full(f.d,.3),np.full(f.d,.1)]
    fitted,intercept=solve(f,z[ix],tau,4.)
    F=X[ix]-X[ix].mean(0)
    P=np.column_stack([op.rc(col) for col in np.eye(op.d)])
    ref=np.linalg.solve(F.T@F+4*np.linalg.inv(.2*np.eye(f.d)+.1*P),F.T@z[ix])
    np.testing.assert_allclose(fitted,ref,atol=1e-5)
np.testing.assert_allclose(mat[0].T@mat[1]/len(x),0,atol=1e-12)
print('PASS Walsh, orthogonality, tilt, adjoint, reverse complement and dense ridge')
from adapt import Adapted
p=np.array([.22,.19,.28,.31])
w=p[x].prod(1)
for tilt in [False,True]:
    op=Adapted(x,3,tilt,p)
    X=np.column_stack([op.forward(e) for e in np.eye(op.d)])
    np.testing.assert_allclose(X.T@(w[:,None]*X),np.eye(op.d),atol=1e-12)
    np.testing.assert_allclose(op.backward(z),X.T@z,atol=1e-11)
print('PASS product reference')
for _ in range(100):
    energy,variance=rng.exponential(size=(2,10))
    weight=energy+variance
    a=energy/weight
    shared=energy.sum()/weight.sum()
    def risk(z):return ((1-z)**2*energy+z*z*variance).sum()
    gap=risk(shared)-risk(a)
    np.testing.assert_allclose(gap,weight@((a-shared)**2),atol=1e-12)
    pair=np.outer(weight,weight)*(a[:,None]-a[None,:])**2
    np.testing.assert_allclose(gap,pair.sum()/(2*weight.sum()),atol=1e-12)
print('PASS refinement identity')
