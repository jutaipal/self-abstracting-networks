import numpy as np
from model import Model,prepare,scan,gradient,shape,back,softmax,dot
from mechanics import prox,group
from divergence import kl,constrain

def main():
    m=Model()
    rng=np.random.default_rng(1822)
    raw=rng.integers(0,4,(19,80),dtype=np.uint8)
    raw[0]=0
    raw[1]=3
    x,bg=prepare(raw)
    assert np.all(bg.sum(1)==237)
    p=m.anchor(m.init[0])
    q=softmax(np.log(p)+rng.normal(size=p.shape),axis=1)
    z,ids=scan(x,m.off,q)
    g=rng.normal(size=z.shape)
    actual=gradient(x,m.off,ids,g)
    exact=np.zeros_like(actual)
    for j,(a,b) in enumerate(zip(m.off,m.off[1:])):
        w=b-a
        log=np.log(4*q[a:b]).astype(np.float32)
        cols=np.arange(w)
        scores=[]
        for start in (0,96):
            windows=np.lib.stride_tricks.sliding_window_view(x[:,start:start+80],w,axis=1)
            scores.append(np.add.accumulate(log[cols,windows],axis=2)[:,:,-1])
        scores=np.hstack(scores)
        flat=scores.argmax(1)
        arg=flat%(81-w)+96*(flat//(81-w))
        np.testing.assert_array_equal(ids[:,j],arg)
        np.testing.assert_allclose(z[:,j],scores.max(1),atol=1e-6)
        for i in range(len(raw)):
            exact[a+cols,x[i,arg[i]+cols]]+=g[i,j]
    np.testing.assert_allclose(actual,exact,atol=1e-12)
    print('PASS both strands, widths, boundary sites, ties and derivatives')

    # Directional derivatives through the TV projection, on both sides of the cap.
    for amount in (.01,1.2):
        delta=amount*rng.normal(size=p.shape)
        a=np.log(p)
        da,dd,v=rng.normal(size=(3,*p.shape))
        e,q,s=shape(p,delta)
        assert (.5*np.abs(e-p).sum(1)<=.100000001).all()
        gd,gp=back(p,q,s,v)
        def loss(t):
            return np.sum(v*shape(softmax(a+t*da,axis=1),delta+t*dd)[0])
        diff=(loss(1e-6)-loss(-1e-6))/2e-6
        np.testing.assert_allclose(diff,np.sum(dd*gd+da*gp),atol=1e-6)
    print('PASS TV, gradients through alpha and shape logits')

    trial=rng.normal(size=p.shape)
    budget=np.linspace(.001,.05,50)
    constrained=constrain(m,p,trial,budget)
    assert (kl(m,p,constrained)<=budget+1e-10).all()
    print('PASS KL caps')
    old=rng.normal(size=p.shape)
    k=np.full(50,.01)
    locked,held=prox(m,p,old,old,k,1.)
    assert held==1 and np.array_equal(locked,old)
    free,held=prox(m,p,old,trial,k,0)
    np.testing.assert_allclose(free,trial/1.01,atol=1e-14)
    moved,held=prox(m,p,old,trial,k,.04)
    norm=lambda x: np.sqrt(group(m,p*(x-dot(p,x))**2))
    residual=trial-1.01*moved
    np.testing.assert_allclose(norm(residual),.04,atol=1e-12)
    print('PASS sticking away from origin, spring-only limit and sliding force')
    data=np.load('scaled.npz')
    a,b=prepare(data['x'][300000:320000])
    pred=m.predict(a,b,m.init)
    np.testing.assert_allclose(np.mean((data['y'][300000:320000]-pred)**2),3.4395311,atol=2e-5)
    print('PASS alpha checkpoint replay')

if __name__=='__main__':
    main()
