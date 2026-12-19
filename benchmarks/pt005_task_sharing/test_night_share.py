import night_share as ns
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

def test_metrics():
    r=np.random.default_rng(100)
    for _ in range(30):
        y=r.integers(-3,6,size=75).clip(0)
        p=r.integers(-8,6,size=75)
        expected=np.corrcoef(rankdata(y[y>0],method='dense'),rankdata(p[y>0],method='dense'))[0,1]
        np.testing.assert_allclose(ns.metric(y,p),[average_precision_score(y>0,p),expected],atol=1e-10)

def test_gradients():
    r=np.random.default_rng(42)
    x=r.normal(size=(5,15,8))
    t=ns.targets(r.poisson(.6,size=(5,15)))[0]
    for name in ns.MODELS[:3]:
        a=[v.astype(float) for v in ns.init(r,8,6,name)]
        _,g=ns.gradients(x,t,a)
        for i in range(4):
            h=r.normal(size=a[i].shape)
            def perturbed(k):
                b=a.copy()
                b[i]=a[i]+k*h
                return ns.loss_grad(ns.forward(x,b)[0],t)[0]
            np.testing.assert_allclose((perturbed(1e-5)-perturbed(-1e-5))/2e-5,(h*g[i]).sum(),atol=1e-6)

def test_projection():
    r=np.random.default_rng(42)
    a=ns.init(r,8,12,'multi')
    x=r.normal(size=(5,100,8)).astype('f')
    b=ns.function_basis(a,x)
    assert ns.shrink(a,4,b) is a
    np.testing.assert_allclose(np.ptp(ns.shrink(a,0,b)[2],axis=0),0)
    def pred(m):
        return ns.forward(x.reshape(1,-1,8),m)[0]
    f=pred(a)
    s=np.linalg.svd((f-f.mean(0)).reshape(5,-1),compute_uv=False)
    for rank in (1,2):
        err=np.sum((f-pred(ns.shrink(a,rank,b)))**2)
        np.testing.assert_allclose(err,(s[rank:]**2).sum(),rtol=2e-5)
        assert err<=np.sum((f-pred(ns.shrink(a,rank)))**2)+1e-5

if __name__=='__main__':
    test_metrics()
    test_gradients()
    test_projection()
    print('Metrics, gradients and projection verified.')
