"""Test the insertion process and screens with NumPy/SciPy alone."""
import numpy as np
import observed as R
import trap as T
if __name__=='__main__':
    r, ids, motifs, eff, prob = T.design(71001)
    for const in (0,1):
        x, present = T.generate(r,128,motifs,np.full_like(prob,const))
        assert x.shape==(128,136) and np.all(present==const)
        if const:
            assert np.all(R.matrix(x)[:,ids].toarray()==1)
    # Exact finite check of population covariance for every latent column.
    P=((np.arange(2**17)[:,None] >> np.arange(17))&1).astype(float)
    weights=np.prod(np.where(P==1,prob,1-prob),axis=1)
    y=T.target(P,eff)
    cov=(P-prob).T @ (weights*y)
    assert np.max(abs(cov[1:9]))<1e-10
    assert np.max(abs(cov[-4:]))<1e-10
    print('17/17 insertions retained, largest absolute gated covariance',max(abs(cov[1:9])))
    T.main(71001,24000)
