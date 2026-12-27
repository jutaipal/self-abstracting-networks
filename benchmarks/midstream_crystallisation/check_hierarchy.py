"""Numerical gradients, data partitions and feedback controls."""
from hierarchy import *


def gradient():
    rng = np.random.default_rng(90200)
    x = rng.normal(size=(2,K,B,D))
    b = rng.normal(0,.3,(2,3,K,D,H))
    q = rng.normal(0,.4,(3,H,R))
    a = np.array([0.,.4,.8])[:,None,None,None]
    target = rng.normal(size=(N,N))
    def objectives(b,q):
        u,v = encode(x,b,q,a)[-1]
        diff = u@v.swapaxes(-1,-2)-target
        return np.array([.5*(diff[:,m]**2).sum() for m in (LOCAL,~LOCAL)])
    cache = encode(x,b,q,a)
    u,v = cache[-1]
    e = u@v.swapaxes(-1,-2)-target
    da,dq = backward(cache,q,a,np.array([e*LOCAL,e*(~LOCAL)]))
    db = x[:,None,None].swapaxes(-1,-2)@da.reshape(2,2,3,K,B,H)
    eps = 1e-5
    for param in ('bottom','head','joint'):
        for _ in range(5):
            h = rng.normal(size=b.shape)*(param!='head')
            l = rng.normal(size=q.shape)*(param!='bottom')
            h /= np.linalg.norm(h)+1e-15
            l /= np.linalg.norm(l)+1e-15
            num = (objectives(b+eps*h,q+eps*l)-objectives(b-eps*h,q-eps*l))/(2*eps)
            exact = (db*h[:,None]).sum((0,2,3,4,5))+(dq*l).sum((1,2,3))
            np.testing.assert_allclose(num,exact,rtol=2e-6,atol=1e-6)
    print('15 directional gradient checks passed separately for local and cross losses')


if __name__=='__main__':
    gradient()
    for seed in range(90101,90117):
        (x,m,y,b,q),(check,c),(t,f,xnew,new) = world(seed,False,True)
        data,val,rep = world(seed,True,True)
        assert not np.any(m&check|m&t|check&t)
        assert (y[~m]==0).all() and (c[~check]==0).all()
        assert np.unique(np.concatenate([x,xnew],axis=2).reshape(-1,D),axis=0).shape[0]==4*N
        for left,right in [(m,data[1]),(x,data[0]),(y[LOCAL],data[2][LOCAL]),(check,val[0]),
                           (t,rep[0]),(new,rep[-1]),(f,rep[1])]:
            np.testing.assert_array_equal(left,right)
    print('paired nuisance control and disjoint descriptors and cell partitions passed')
    data,_,_ = world(90999,False,True)
    snapshots = fit(90999,data)
    for t,(linear,b,q,a) in snapshots.items():
        if t>=1000:
            assert not a.any()
        if t<=1000:
            np.testing.assert_array_equal(linear[:,1],linear[:,2])
            np.testing.assert_array_equal(q[1],q[2])
            np.testing.assert_array_equal(b[:,1],b[:,2])
        if t<=316:
            np.testing.assert_array_equal(q[8],q[1])
            np.testing.assert_array_equal(b[:,8],b[:,1])
    values = predict(data[0],snapshots[1778])
    assert values.shape==(len(ARMS),N,N)
    for i in range(3):
        l,r = (data[0]@linear[:,i]).reshape(2,N,R)
        np.testing.assert_allclose(values[i],l@r.T)
    print('release, delayed insertion, linear heads and read checkpoints passed')
