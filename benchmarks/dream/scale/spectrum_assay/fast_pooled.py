"""Matrix-free grouped word lookup, same parent spectral contrast algebra.
Only int32 word indices are cached (320 MB for one million 80bp rows).
"""
from pathlib import Path
import ctypes as C
import numpy as np
from spectrum import Pooled,filtered
from scipy.sparse.linalg import cg,LinearOperator

lib=C.CDLL(str(Path(__file__).resolve().with_name('pooled.so')))
v=C.c_void_p;i=C.c_int
lib.encode.argtypes=[i,i,i,v,v];lib.encode.restype=None
lib.pooled_dot.argtypes=[i,i,v,v,v,i,v];lib.pooled_dot.restype=None
lib.pooled_adj.argtypes=[i,i,i,v,v,i,v,v];lib.pooled_adj.restype=None

class FastPooled(Pooled):
    def __init__(self,x,k,tilt=False):
        x=np.ascontiguousarray(x,np.uint8)
        assert x.ndim==2 and len(x)>0 and x.shape[1]==80 and x.max()<4
        super().__init__(x[:1],k,tilt) # metadata, scale, Walsh / RC operations
        self.dim=self.X.shape[1]
        del self.X
        if tilt:del self.T
        self.n,self.L=x.shape
        self.idx=np.empty(x.shape,np.int32)
        lib.encode(self.n,self.L,k,x.ctypes.data,self.idx.ctypes.data)
    def forward(self,b):
        z=np.asarray(b)*self.scale
        t=self.lut(z)
        if self.tilt:a=self.lut(z*self.mid);q=t
        else:a=t;q=t
        out=np.empty(self.n,np.float64)
        lib.pooled_dot(self.n,self.L,self.idx.ctypes.data,a.ctypes.data,q.ctypes.data,int(self.tilt),out.ctypes.data)
        return out
    def backward(self,y):
        y=np.ascontiguousarray(y,np.float64);assert y.shape==(self.n,)
        u=np.empty(self.dim);v=np.empty(self.dim)
        lib.pooled_adj(self.n,self.L,self.dim,self.idx.ctypes.data,y.ctypes.data,int(self.tilt),u.ctypes.data,v.ctypes.data)
        z=self.dual(u)
        if self.tilt:z=self.dual(v)+z*self.mid
        return z*self.scale

def solve_trace(op,y,tau,noise):
    root=filtered(op,tau,noise)
    def center(v):return v-v.mean()
    def action(u):
        b=root(u)
        return u+root(op.backward(center(op.forward(b)))-op.n*b)
    rhs=root(op.backward(center(y)))
    it=0
    def callback(_):
        nonlocal it;it+=1
    u,status=cg(LinearOperator((op.d,op.d),matvec=action,dtype=float),rhs,rtol=1e-5,maxiter=120,callback=callback)
    if status:raise RuntimeError(('cg',status,it))
    rr=np.linalg.norm(action(u)-rhs)/max(np.linalg.norm(rhs),1e-30)
    b=root(u);m=float(y.mean()-op.forward(b).mean())
    assert np.isfinite(b).all() and rr<1.01e-5
    return b,m,it,float(rr)

def test():
    rng=np.random.default_rng(501)
    x=rng.integers(0,4,(113,80),dtype=np.uint8);y=rng.normal(size=len(x))
    for k,tilt in [(3,False),(8,False),(6,True)]:
        a=Pooled(x,k,tilt);b=FastPooled(x,k,tilt);t=rng.normal(size=a.d)
        np.testing.assert_array_equal(a.X.indices.reshape(x.shape),b.idx)
        np.testing.assert_allclose(a.forward(t),b.forward(t),rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(a.backward(y),b.backward(y),rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(y@b.forward(t),t@b.backward(y),rtol=1e-12,atol=1e-9)
    print('PASS word indexes, forward, adjoint, dot-product identity')
if __name__=='__main__':test()
