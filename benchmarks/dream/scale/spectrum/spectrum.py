"""Translation-pooled DNA contrasts. Orthogonal under independent uniform letters."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg,LinearOperator

def walsh(v):
    # Unnormalised, self-adjoint, 2-bit Walsh characters in A,C,G,T order.
    a=np.array(v,dtype=float,copy=True)
    h=1
    while h<a.size:
        b=a.reshape(-1,2*h)
        left=b[:,:h].copy()
        b[:,:h]+=b[:,h:]
        b[:,h:]=left-b[:,h:]
        h*=2
    return a

class Pooled:
    def __init__(self,x,k,tilt=False):
        n,L=x.shape
        self.n=n
        self.k=k
        self.tilt=tilt
        D=4**k
        self.D=D
        self.d=D-D//4
        # Store each word at its start. The last k-1 suffixes have their own tables.
        idx=np.zeros((n,L),dtype=np.int32)
        for j in range(k):
            idx[:,:L-j]*=4
            idx[:,:L-j]+=x[:,j:]
        offset=D
        for j in range(k-1,0,-1):
            idx[:,L-j]+=offset
            offset+=4**j
        self.X=sparse.csr_matrix((np.ones(n*L),idx.ravel(),np.arange(n+1,dtype=np.int32)*L),shape=(n,offset))
        if tilt:
            self.T=sparse.csr_matrix((np.tile(np.arange(L,dtype=float)-(L-1)/2,n),
                                      self.X.indices,self.X.indptr),shape=self.X.shape)
        digits=(np.arange(D//4,D)[:,None]//(4**np.arange(k-1,-1,-1)))%4
        self.span=k-(digits[:,::-1]!=0).argmax(1)
        self.degree=(digits!=0).sum(1)
        self.rev=(digits@(4**np.arange(k)))*(4**(k-self.span))-D//4
        sign=np.array([1.,-1.,-1.,1.])[digits].prod(axis=1)
        self.sign=-sign if tilt else sign
        self.mid=(self.span-1)/2
        length=L+1-self.span
        self.scale=1/np.sqrt(length*(length**2-1)/12 if tilt else length)
        assert np.array_equal(self.rev[self.rev],np.arange(self.d))

    def lut(self,b):
        a=np.zeros(self.D)
        a[self.D//4:]=b
        return np.concatenate([walsh(a[::4**i]) for i in range(self.k)])

    def dual(self,s):
        a=np.zeros(self.D)
        p=0
        for i in range(self.k):
            size=self.D//4**i
            a[::4**i]+=walsh(s[p:p+size])
            p+=size
        return a[self.D//4:]

    def forward(self,b):
        z=b*self.scale
        if self.tilt:
            return self.T@self.lut(z)+self.X@self.lut(z*self.mid)
        return self.X@self.lut(z)

    def backward(self,y):
        z=self.dual(self.X.T@y)
        if self.tilt:
            z=self.dual(self.T.T@y)+z*self.mid
        return z*self.scale

    def rc(self,b):
        return b[self.rev]*self.sign

    def parity(self,b):
        r=self.rc(b)
        return .5*(b+r),.5*(b-r)

def estimate(op,y,by_parity=True):
    # Independent half cross-products estimate energy without within-split noise bias.
    n=len(y)//2
    a,b=[op.backward(np.pad(z-z.mean(),pad))/(n-1)
         for z,pad in [(y[:n],(0,n)),(y[n:],(n,0))]]
    weights=[]
    groups=[]
    labels=10*op.span+op.degree
    fixed=op.rev==np.arange(op.d)
    for side,(u,v) in enumerate(zip(op.parity(a),op.parity(b)) if by_parity else [(a,b)]):
        tau=np.zeros_like(u)
        rank=(1+(-1)**side*op.sign*fixed)/2 if by_parity else np.ones_like(u)
        for key in np.unique(labels):
            ix=labels==key
            d=rank[ix].sum()
            if d==0: continue
            cross=float(u[ix]@v[ix])
            tau[ix]=max(0,cross/d)
            groups.append([int(op.tilt),side,int(key//10),int(key%10),int(d),cross])
        weights.append(tau)
    return weights,groups

def filtered(op,tau,noise):
    # Isotropic approximation preconditions the empirical normal equations.
    f=[np.sqrt(t/(op.n*t+noise)) for t in tau]
    def root(b):
        if len(f)==1:return f[0]*b
        return .5*((f[0]+f[1])*b+(f[0]-f[1])*op.rc(b))
    return root

def solve(op,y,tau,noise):
    root=filtered(op,tau,noise)
    def z(v):return v-v.mean()
    def action(u):
        b=root(u)
        return u+root(op.backward(z(op.forward(b)))-op.n*b)
    rhs=root(op.backward(z(y)))
    u,status=cg(LinearOperator((op.d,op.d),matvec=action,dtype=float),rhs,rtol=1e-5,maxiter=60)
    if status: raise RuntimeError(status)
    b=root(u)
    return b,float(y.mean()-op.forward(b).mean())
