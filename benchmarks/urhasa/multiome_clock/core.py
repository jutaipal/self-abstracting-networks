"""Clock readouts and cross-assay maps using only the specified training days."""
import numpy as np

def remove(A,depth):
    # Only nuisance trends use the held library. Applied separately to each assay.
    z=np.log(depth).reshape(len(A),-1)
    z-=z.mean(0)
    D=np.column_stack([np.ones(len(A)),z,z*z])
    return A-D@np.linalg.lstsq(D,A,rcond=None)[0]

class Study:
    def __init__(self,root,key,strict):
        self.p=root/'panel'
        self.key=key
        self.strict=strict
        self.data=np.load(self.p/(key+'.npz'),allow_pickle=False)
        self.days=self.data['days']
        self.times=np.unique(self.days)
        self.names=self.data['names']
        self.n=int(self.data['nr'])
        self.depth=[]
        self.counts=[]
        self.cells=[]
        for name in self.names:
            q=self.p/name
            z=np.load(q/'meta.npz')
            D=np.column_stack((z['r'],z['a'])).astype(float)
            keep=D.min(1)>=(1000 if strict else 500)
            self.depth.append(D[keep])
            self.counts.append(np.load(q/'counts.npy')[keep])
            self.cells.append(z['bar'][keep])
            assert len(self.cells[-1])==len(set(self.cells[-1]))>50
    def split(self,k):
        te=np.flatnonzero(self.days==self.times[k])
        tr=np.flatnonzero(self.days!=self.times[k])
        assert not set(self.days[te])&set(self.days[tr])
        return tr,te
    def panels(self,tag,train):
        ix=self.data[str(self.strict)+'_'+tag]
        means=self.data['means'][train,self.strict]
        v=means.var(axis=0)
        u=self.data['union']
        for m,ok in enumerate([u<self.n,u>=self.n]):
            j=np.flatnonzero(ok)
            assert np.array_equal(ix[m],j[np.argsort(-v[j],kind='stable')[:128]])
        X=[tuple(np.sqrt(self.counts[i][:,ix[m]]/self.depth[i][:,m,None]) for m in (0,1))
           for i in range(len(self.days))]
        for i,j in enumerate(train):
            for m in (0,1):
                np.testing.assert_allclose(X[j][m].mean(0),means[i,ix[m]],atol=1e-12,rtol=0)
        return X,u[ix]
    def weights(self,tr):
        return np.array([1/(len(np.unique(self.days[tr]))*sum(self.days[tr]==self.days[i])) for i in tr])
    def clock(self,tr,te,X,m):
        # Map each held cell onto the training time centroids. The resulting weights
        # can be multiplied by any time labelling, for exact blocked permutations.
        data=[x[m] for x in X] if m<2 else [np.log(z) for z in self.depth]
        loc=np.array([data[i].mean(0) for i in tr])
        w=self.weights(tr)
        mu=w@loc
        sd=np.sqrt(w@np.array([np.mean((data[i]-mu)**2,0) for i in tr]))
        sd=np.maximum(sd,0.05*np.median(sd[sd>0]))
        Z=(loc-mu)/sd
        T=np.array([(self.days[tr]==d) for d in self.times],float).T
        b=w@T
        gram=Z@Z.T
        ridge=.01*max(1e-10,w@np.diag(gram))
        W=Z.T@np.linalg.solve(gram+np.diag(ridge/w),T-b)
        ans={i:((data[i]-mu)/sd)@W+b for i in te}
        for i in te:
            assert np.all(ans[i][:,self.times==self.days[i]]==0)
            np.testing.assert_allclose(ans[i].sum(1),1,atol=1e-9)
        return ans
    def centred(self,tr,X):
        R=[tuple(remove(x[m],self.depth[i][:,m]) for m in (0,1)) for i,x in enumerate(X)]
        w=self.weights(tr)
        rms=np.sqrt(np.tensordot(w,np.array([[np.mean(y*y,0) for y in R[i]] for i in tr]),axes=1))
        rms=np.maximum(rms,.1*np.median(rms,axis=1)[:,None])
        return [(x/rms[0],y/rms[1]) for x,y in R]
    def maps(self,tr,R,m):
        return reduced([(R[i][m],R[i][1-m]) for i in tr],self.weights(tr))

def reduced(pairs,w):
    # Minimise E||Y-XB||^2 + ||B||^2 with/without a rank constraint.
    gram=sum(a*(x.T@x)/len(x) for a,(x,y) in zip(w,pairs))
    cross=sum(a*(x.T@y)/len(x) for a,(x,y) in zip(w,pairs))
    L=np.linalg.cholesky(gram+np.eye(len(gram)))
    U=np.linalg.solve(L,cross)
    l,s,r=np.linalg.svd(U,full_matrices=False)
    B=np.linalg.solve(L.T,U)
    one=np.linalg.solve(L.T,np.outer(l[:,0]*s[0],r[0]))
    assert np.isfinite(B).all() and np.isfinite(one).all()
    return one,B
