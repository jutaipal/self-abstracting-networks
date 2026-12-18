"""Reproduce the archived, validation-selected 1–5 count baseline."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
def kmers(x,maxk,chunk=12000):
    parts=[]
    for i in range(0,len(x),chunk):
        z=x[i:i+chunk].astype(np.int32); ids=np.zeros_like(z,dtype=np.int32)
        cs=[]
        for k in range(1,maxk+1):
            if k==1:ids=z
            else:ids=ids[:,:-1]*4+z[:,k-1:]
            n,L=ids.shape
            mat=sparse.coo_matrix((np.ones(n*L,np.float32),(np.repeat(np.arange(n,dtype=np.int32),L),ids.ravel())),shape=(n,4**k)).tocsr()
            cs.append(mat)
        parts.append(sparse.hstack(cs,format='csr'))
    return sparse.vstack(parts,format='csr')


if __name__=='__main__':
    x=np.load('x.npy')
    y=np.load('y.npy')[:300000]
    X=kmers(x[:300000],5)
    sc=StandardScaler(with_mean=False,copy=False)
    X=sc.fit_transform(X)
    model=Ridge(alpha=100,solver='lsqr',tol=1e-4,max_iter=150).fit(X,y)
    pred=[model.predict(X)]
    del X
    for batch in np.array_split(x[300000:],8):
        pred.append(model.predict(sc.transform(kmers(batch,5))))
    np.save('short.npy',np.concatenate(pred))
