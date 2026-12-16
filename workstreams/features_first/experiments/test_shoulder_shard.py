"""Run from the repository root: python experiments/test_shoulder_shard.py."""
import numpy as np
from shoulder_shard import D,N,IDX,MASK,NEI,POP,contrast

def test_product_identity():
    rng=np.random.default_rng(128); anchor=8531
    q=rng.uniform(.06,.14,D)
    dif=((IDX[:,None]^anchor)&MASK)!=0
    s=1e10*np.prod(np.where(dif,q,1-q),axis=1)+2
    b=np.full(N,2.)
    for weight in (0.,1.):
        z,p,d=contrast(s,b,anchor,weight,den_z=0)
        valid=np.isfinite(p)
        expected=(s-b)+(np.where(~dif,(s-b)[NEI],0).sum(axis=1) if weight else 0)
        assert np.max(abs(d[valid])/expected[valid])<1e-10
        j=int(IDX[POP[IDX^anchor]==5][0])
        u=contrast(s,b,anchor,weight,only=j)
        assert np.allclose([p[j],d[j]],[u[1][j],u[2][j]])

if __name__=='__main__':
    test_product_identity()
    print('passed')
