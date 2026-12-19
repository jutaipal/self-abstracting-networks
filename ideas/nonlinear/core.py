"""NumPy ReLU layer, exact Gaussian-smoothed curvature, and mechanism tests."""
import numpy as np

def phi(t):
    return np.exp(-t*t/2) / np.sqrt(2*np.pi)


def data(seed, case='orthogonal', n=2048, d=20):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    u = q[:, :6].copy()
    if case == 'overlap':
        u = (np.sqrt(.7)*u + np.sqrt(.3)*q[:, [6]])
    elif case not in ('orthogonal', 'tied'):
        raise ValueError(case)
    a = np.array([2.4, -1.9, 2.2, -1.7, 2.8, -2.5])
    t = np.array([.02, .14, .61, .88, 1.38, 1.65])
    if case == 'tied':
        a[2] = a[0]*phi(t[0])/phi(t[2])
        a[5] = a[4]*phi(t[4])/phi(t[5])
    def draw(m, noise):
        x = rng.normal(size=(m,d))
        return x, np.maximum(x @ u - t, 0) @ a + noise*rng.normal(size=m)
    return draw(n, .8), draw(1024, .8), draw(4096, 0.), (u,t,a,q[:, 7:10])


def predict(x, net):
    w,b,v,linear,intercept = net
    return np.maximum(x @ w + b, 0) @ v + x @ linear + intercept[0]


def init(d, width, seed, center=0.):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(d,width))/np.sqrt(d), np.zeros(width),
            rng.normal(size=width)/np.sqrt(width), np.zeros(d), np.array([float(center)]))


def train(train_set, valid, start, seed, epochs=80, lr=.006, skip=False):
    """Adam with validation checkpoint every four epochs, including the start."""
    x,y = train_set
    rng = np.random.default_rng(seed)
    net = tuple(z.copy() for z in start)
    w,b,v,c,d = net
    best = (np.inf, None, None)
    m,s = [[np.zeros_like(p) for p in net] for _ in range(2)]
    step = 0
    for epoch in range(epochs+1):
        if epoch % 4 == 0 or epoch == epochs:
            loss = np.mean((predict(valid[0],net) - valid[1])**2)
            if loss < best[0]:
                best = loss, tuple(p.copy() for p in net), epoch
        if epoch == epochs:
            break
        for ix in np.array_split(rng.permutation(len(x)), max(1, len(x)//128)):
            xx = x[ix]
            h = np.maximum(xx @ w + b, 0)
            err = (h @ v + xx @ c + d[0] - y[ix]) / len(ix)
            dh = (h>0) * (err[:,None]*v)
            grad = [xx.T @ dh, dh.sum(0), h.T @ err,
                    xx.T @ err if skip else np.zeros_like(c), np.array([err.sum()])]
            step += 1
            for p,g,mt,st in zip(net,grad,m,s):
                mt[:] = .9*mt + .1*g
                st[:] = .999*st + .001*g*g
                p -= lr * (mt/(1-.9**step))/(np.sqrt(st/(1-.999**step))+1e-8)
    return best


def canonical(net):
    w,b,v,_,_ = net
    norm = np.linalg.norm(w,axis=0)
    norm[norm==0] = 1.
    return w/norm, -b/norm, v*norm


def curvature(net):
    u,t,a = canonical(net)
    return (u*(a*phi(t))) @ u.T


def axes(m):
    s,u = np.linalg.eigh(m)
    order = np.argsort(-abs(s))
    return s[order], u[:,order]


def extract(net, r):
    """One hinge per leading curvature direction. Affine readout refitted separately."""
    u,t,a = canonical(net)
    lam,z = axes(curvature(net))
    lam,z = lam[:r],z[:,:r]
    third = (a*phi(t)*t) @ (u.T @ z)**3
    b = np.divide(third, lam, out=np.zeros_like(third), where=abs(lam)>1e-9)
    return z, np.clip(b,-2.5,2.5)


def readout(train_set,valid,z,t,penalties=(.1,1.,10.,100.),affine=True):
    x,y = train_set
    h = np.maximum(x @ z-t,0.)
    f = np.column_stack((h,x)) if affine else h
    mean = f.mean(0)
    f = f-mean
    gram, rhs = f.T @ f, f.T @ (y-y.mean())
    best = (np.inf,None,None)
    for pen in penalties:
        coeff = np.linalg.solve(gram+pen*np.eye(len(rhs)),rhs)
        linear = coeff[len(t):] if affine else np.zeros(x.shape[1])
        model = (z,-t,coeff[:len(t)],linear,np.array([y.mean()-mean@coeff]))
        loss = np.mean((predict(valid[0],model)-valid[1])**2)
        if loss < best[0]:
            best = loss, model, pen
    return best


def score(model, test, truth):
    """Evaluate after fitting. Probe bends with paired three-point interventions."""
    u,t,a,null = truth
    xx,y = test
    risk = np.mean((predict(xx,model)-y)**2)
    ratios = []
    # The dual perturbation changes only one teacher preactivation.
    dual = np.linalg.pinv(u).T
    for j,direction in enumerate(np.column_stack((dual,null)).T):
        x = xx[:384]
        pos = t[j] if j<len(t) else 1.5
        axis = u[:,j] if j<len(t) else direction
        mid = x + (pos-x@axis)[:,None]*direction
        h = .75*direction
        bend = np.mean(predict(mid+h,model)+predict(mid-h,model)-2*predict(mid,model))/.75
        ratios.append(bend/a[j] if j<len(t) else bend)
    ratios = np.array(ratios)
    match = abs(u.T @ canonical(model)[0]).max(1)
    return np.r_[risk, match.mean(), match[4:].mean(),
                 ratios[:4].mean(), ratios[4:6].mean(),
                 np.mean((ratios[4:6]>=.5)&(ratios[4:6]<=1.5)),
                 np.mean(ratios[6:]**2)**.5,ratios[:6]]
