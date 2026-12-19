"""A shared Boolean rule and a lookup fit all training targets identically."""
import itertools
import numpy as np
from algebra import rewire

N, WIDTH = 128, 64
CHECKS = (0,1,2,4,8,16,32,64,128,256)
EDITS = (4,16,32)


def effects(z):
    parent = (z[:,:2]>0).all(1).astype(float)
    child = (z[:,:4]>0).all(1).astype(float)
    return np.column_stack((parent-.25,child-.0625))


def task(seed, scale, code='simplex'):
    rng = np.random.default_rng(seed)
    bits = np.array(list(itertools.product((-1.,1.),repeat=8)))
    sign = np.prod(bits,axis=1)
    a,b = (rng.permutation(bits[sign==s]) for s in (1,-1))
    # The identity block is centered. Rotate everything together before fitting.
    rot = np.linalg.qr(rng.normal(size=(N+8,N+8)))[0]
    if code == 'simplex':
        ids = np.eye(N)
    elif code == 'dense':
        ids = rng.normal(size=(N,N))/np.sqrt(N)
    else:
        raise ValueError(code)
    ids = scale*(ids-ids.mean(0))
    signal, probe, tag = a@rot[:8], b@rot[:8], ids@rot[8:]
    return signal+tag, effects(a) @ [2.,-3.], (probe,tag,effects(b))


def start(seed, d):
    rng = np.random.default_rng(seed+31000)
    return (rng.normal(size=(d,WIDTH))/np.sqrt(d),np.zeros(WIDTH),
            rng.normal(size=WIDTH)/np.sqrt(WIDTH),np.zeros(1))


def hidden(x,net):
    w,b,_,_ = net
    return np.maximum(x@w+b,0.)


def output(x,net):
    return hidden(x,net)@net[2]+net[3][0]


def checkpoints(x,y,seed,mode='none',edits=EDITS,checks=CHECKS,views=None):
    """Full-batch Adam. Restart the optimiser at every edit, including controls."""
    net = start(seed,x.shape[1])
    w,b,v,c = net
    for step in range(max(checks)+1):
        if step in checks:
            yield step,tuple(p.copy() for p in net)
        if step==max(checks):
            break
        if step==0 or step in edits:
            if step in edits:
                rewire(x,net,mode,seed+step,views)
            m,s = [[np.zeros_like(p) for p in net] for _ in range(2)]
            k=0
        h = hidden(x,net)
        err = (h@v+c[0]-y)/len(x)
        dh = (h>0)*(err[:,None]*v)
        grads = (x.T@dh,dh.sum(0),h.T@err,np.array([err.sum()]))
        k+=1
        for p,g,m1,m2 in zip(net,grads,m,s):
            m1[:] = .9*m1+.1*g
            m2[:] = .999*m2+.001*g*g
            p -= .004*(m1/(1-.9**k))/(np.sqrt(m2/(1-.999**k))+1e-8)


def grid(net,probe):
    """Evaluate every crossing without materialising a large input tensor."""
    x,tag,_ = probe
    w,b,_,_ = net
    return np.maximum((x@w)[:,None,:]+(tag@w)[None,:,:]+b,0.)


def behavior(x,y,probe,net,h=None):
    if h is None:
        h = grid(net,probe)
    g = probe[2]@[2.,-3.]
    f = h@net[2]+net[3][0]
    row,col = f.mean(1),f.mean(0)
    rates = np.linalg.lstsq(probe[2],row,rcond=None)[0] / [2.,-3.]
    return dict(train=np.mean((output(x,net)-y)**2),
                rule_gain=g@row/(g@g),id_gain=y@col/(y@y),
                parent=rates[0],exception=rates[1],
                rule_mse=np.mean((f-g[:,None])**2),
                lookup_mse=np.mean((f-y[None,:])**2),
                mixed_mse=np.mean((f-.5*(g[:,None]+y[None,:]))**2))

def pair_inputs(x,tag,seed,wrong=False):
    """Rearrange visible factors of training examples. Excludes all held-out states."""
    rng = np.random.default_rng(seed+22900)
    vary = x-tag if wrong else tag
    return np.stack([x-vary+ rng.permutation(vary) for _ in range(3)])
