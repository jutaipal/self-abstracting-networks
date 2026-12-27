"""Feature-level transfer through context-specific encoders and a shared bottleneck."""
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

K,B,D,H,R = 8,8,4,6,2
N = K*B
LOCAL = np.equal.outer(np.arange(N)//B,np.arange(N)//B)
OUT = Path('hierarchy')
READS = (100,316,562,1000,1778)
ARMS = ('linear_weighted','linear_equal','linear_early','weighted','equal','early','upper_only','lower_only','wave','shake',
        'feedback','delayed','pulse')
# First arm is a separate linear model. Remaining arms share identical initial parameters.
M = len(ARMS)-3
RIDGE = .002
RATE = .035
HEAD_RATE = .0025
FIELDS = 'seed step arm train validation familiar new within_new all_new sign_error catastrophic excess'.split()


def world(seed,scramble=False,masked=False):
    rng,split,noise,init,flip = map(np.random.default_rng,np.random.SeedSequence([seed,901]).spawn(5))
    x = rng.normal(size=(2,K,2*B,D))
    x *= np.sqrt(D)/np.linalg.norm(x,axis=-1,keepdims=True)
    # Per-context orientation is unknown. A common rule combines pairs of saturated coordinates.
    q = np.linalg.qr(rng.normal(size=(2,K,D,D)))[0]
    z = np.tanh(1.4*(x@q))
    z = (z[...,::2]+z[...,1::2])/np.sqrt(2)
    def matrix(part):
        u,v = z[:,:,part].reshape(2,N,R)
        return (u*[1.,.75])@v.T
    familiar,new = matrix(slice(B)),matrix(slice(B,None))
    order = np.empty((N,N),int)
    for i in range(0,N,B):
        for j in range(0,N,B):
            order[i:i+B,j:j+B] = (split.permutation(B)[:,None]+split.permutation(B))%B
    n = np.where(LOCAL,6,1)
    fit,check,test = order<n,order==n,order>n
    assert [m.sum() for m in (fit,check,test)]==[832,512,2752]
    assert np.all(fit.astype(int)+check+test==1)
    labels = familiar+noise.normal(0,.30,(N,N))
    if scramble:
        signs = flip.choice([-1.,1.],(K,K))
        np.fill_diagonal(signs,1.)
        labels[~test] *= signs.repeat(B,0).repeat(B,1)[~test]
    if masked:
        labels[test] = np.nan
    bottom = init.normal(0,.28,(2,K,D,H))
    head = np.linalg.qr(init.normal(size=(H,R)))[0]
    return (x[:,:,:B],fit,np.where(fit,labels,0.),bottom,head), (check,np.where(check,labels,0.)),(test,familiar,x[:,:,B:],new)


def gates(t,random_side):
    # Cross-example gradient multipliers for bottom and head, plus recurrent gain.
    u,v,a = np.ones(M),np.ones(M),np.zeros(M)
    phase = np.sin(2*np.pi*(t%200)/200)
    if t<1000:
        u[3],v[4] = 0.,0.
        u[5],v[5] = 1.-phase,1.+phase
        u[6],v[6] = 2*random_side,2*(1-random_side)
        a[7],a[8],a[9] = .4,.4*(t>=316),.4*(1+phase)
    return u,v,a[:,None,None,None]


def encode(x,bottom,head,alpha):
    # First pass up, a tied projection back down, then a second pass up.
    act = (x[:,None]@bottom).reshape(2,-1,N,H)
    h0 = np.tanh(act)
    z0 = h0@head
    h1 = np.tanh(act+alpha.transpose(1,0,2,3)*(z0@head.swapaxes(-2,-1)))
    return h0,z0,h1,h1@head


def backward(cache,head,alpha,errors):
    # Two loss channels (same context, cross context). Differentiate the tied path fully.
    h0,z0,h1,z1 = cache
    dz = np.stack([errors@z1[1],errors.swapaxes(-2,-1)@z1[0]])
    h0,z0,h1 = (h[:,None] for h in (h0,z0,h1))  # keep row/column separate from loss channel
    dh = (dz@head.swapaxes(-1,-2))*(1-h1*h1)
    feedback = dh*alpha.transpose(1,0,2,3)
    dz0 = feedback@head
    da = dh+(dz0@head.swapaxes(-1,-2))*(1-h0*h0)
    def T(x):
        return x.swapaxes(-1,-2)
    db = (T(h1)@dz+T(feedback)@z0+T(h0)@dz0).sum(0)
    return da,db


def fit(seed,data):
    x,mask,y,b0,q0 = data
    assert np.all(y[~mask]==0)
    flat,local = mask/13.,mask*np.where(LOCAL,4.,1.)/31
    weights = np.repeat(flat[None],M,axis=0)
    weights[0] = local
    b = np.repeat(b0[:,None],M,axis=1)
    q = np.repeat(q0[None],M,axis=0)
    linear = np.repeat((b0@q0)[:,None],3,axis=1)
    rng = np.random.default_rng([seed,902])
    X = x.swapaxes(-2,-1)
    snapshots = {}
    for t in range(READS[-1]+1):
        if t==1000:
            weights[2:] = local
        if t%10==0:
            random_side = rng.integers(2)
        u,v,a = gates(t,random_side)
        if t in READS:
            # Read the current network. From 1000 onward feedback is off.
            assert np.isfinite(b).all() and np.isfinite(q).all() and np.isfinite(linear).all()
            snapshots[t] = (linear.copy(),b.copy(),q.copy(),a.copy())
        if t==READS[-1]:
            break
        cache = encode(x,b,q,a)
        z = cache[-1]
        err = weights*(y-z[0]@z[1].swapaxes(-2,-1))
        within,cross = err*LOCAL,err*(~LOCAL)
        da,db = backward(cache,q,a,np.stack([within,cross]))
        d = da[:,0]+u[None,:,None,None]*da[:,1]
        b += RATE*(X[:,None]@d.reshape(2,M,K,B,H)-RIDGE*b)
        q += HEAD_RATE*(db[0]+v[:,None,None]*db[1]-RIDGE*q)
        left,right = (x[:,None]@linear).reshape(2,3,N,R)
        g = weights[:3]*(y-left@right.swapaxes(-1,-2))
        d = np.stack([g@right,g.swapaxes(-1,-2)@left]).reshape(2,3,K,B,R)
        linear += RATE*(X[:,None]@d-RIDGE*linear)
    return snapshots


def predict(x,state):
    linear,b,q,a = state
    u,v = encode(x,b,q,a)[-1]
    l,r = (x[:,None]@linear).reshape(2,3,N,R)
    return np.concatenate([l@r.swapaxes(-1,-2),u@v.swapaxes(-2,-1)])


def run(spec,masked=False):
    seed,scramble = spec
    data,(check,confirm),(test,familiar,xnew,new) = world(seed,scramble,masked)
    history = fit(seed,data)
    x,train,y = data[:3]
    rows = []
    for t,state in history.items():
        old = predict(x,state)
        unseen = predict(xnew,state)
        err = unseen-new
        def rmse(diff,where):
            return np.sqrt((diff[:,where]**2).mean(1))
        metrics = [rmse(old-y,train),rmse(old-confirm,check),rmse(old-familiar,test&~LOCAL),
                   rmse(err,~LOCAL),rmse(err,LOCAL),np.sqrt((err**2).mean((1,2))),
                   (unseen[:,~LOCAL]*new[~LOCAL]<0).mean(1),(abs(err)>1.6).mean((1,2)),
                   np.maximum(abs(err)-1.6,0.).mean((1,2))]
        for i,arm in enumerate(ARMS):
            rows.append([seed,t,arm,*[f'{m[i]:.9g}' for m in metrics]])
    return rows


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for k,n in [('shared',16),('scramble',8)]:
            with (OUT/(k+'.tsv')).open('w') as h:
                writer = csv.writer(h,delimiter='\t',lineterminator='\n')
                writer.writerow(FIELDS)
                for i,rows in enumerate(pool.map(run,[(s,k=='scramble') for s in range(90101,90101+n)])):
                    if i==0:
                        assert rows==run((90101,k=='scramble'),True)
                    writer.writerows(rows)
                    if (i+1)%4==0:
                        print(k,i+1,'of',n,flush=True)
