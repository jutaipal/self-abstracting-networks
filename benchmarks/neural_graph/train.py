"""Independent float32 and quantization-aware training. No test-label interface."""
import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits

from san.hasa.neural_archive import DenseReLU

SEEDS = range(74101, 74105)
WIDTHS = (64, 96, 64, 10)
DIVISORS = (4, 8, 8)
EPOCHS = 70
BATCH = 64


def dataset():
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.int64)
    a, b, c = np.split(np.arange(len(X)), [1170, 1440])
    b = b[cdist(X[b], X[c]).min(1) > 10]
    a = a[cdist(X[a], X[np.r_[b,c]]).min(1) > 10]
    distances = [float(cdist(X[u], X[v]).min()) for u,v in [(a,b),(a,c),(b,c)]]
    if min(distances) <= 10:
        raise AssertionError("overlapping images")
    manifest = dict(train=a.tolist(), validation=b.tolist(), test=c.tolist(),
                    closest_train_val_train_test_val_test=distances)
    return [(X[ix], y[ix]) for ix in (a,b,c)], manifest


def fit(train, val, seed, ternary=False, permute=False):
    x, y = train
    vx, vy = val
    rng = np.random.default_rng(seed)
    if permute:
        y = np.random.default_rng(seed+901).permutation(y)
    X = x.astype(np.float32)/16
    Y = np.eye(10, dtype=np.float32)[y]
    params = []
    for i,j in zip(WIDTHS, WIDTHS[1:]):
        params.extend([rng.normal(0, (2/i)**.5, (i,j)).astype(np.float32),
                       np.zeros(j, np.float32)])
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    grids = np.cumprod(DIVISORS)*16

    def effective():
        W, B = params[::2], params[1::2]
        if ternary:
            W = [np.clip(np.rint(w*d), -1, 1)/d for w,d in zip(W,DIVISORS)]
            B = [np.rint(b*float(s))/float(s) for b,s in zip(B,grids)]
        return W, B

    def freeze():
        W, B = effective()
        if ternary:
            return DenseReLU(tuple((w*d).astype(np.int8) for w,d in zip(W,DIVISORS)),
                             tuple((b*float(s)).astype(np.int32) for b,s in zip(B,grids)),
                             int(grids[-1]))
        return DenseReLU(tuple(w.copy() for w in W), tuple(b.copy() for b in B), 16)

    best, score, t, history = None, np.inf, 0, []
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X))
        lr = .003*(.12+.88*np.cos(np.pi*epoch/(2*EPOCHS))**2)
        for start in range(0,len(X),BATCH):
            idx = order[start:start+BATCH]
            t += 1
            W, B = effective()
            H = [X[idx]]
            for i, (w,b) in enumerate(zip(W,B)):
                z = H[-1] @ w + b
                H.append(np.maximum(z,0) if i < len(W)-1 else z)
            grad = (softmax(H[-1],axis=1)-Y[idx])/len(idx)
            grads = [None]*len(params)
            for i in reversed(range(len(W))):
                grads[2*i] = H[i].T @ grad
                grads[2*i+1] = grad.sum(0)
                if i:
                    grad = (grad @ W[i].T)*(H[i]>0)
            for j, (p,g) in enumerate(zip(params,grads)):
                m[j] *= .9
                m[j] += .1*g
                v[j] *= .999
                v[j] += .001*g*g
                p -= lr*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
                if ternary and j%2 == 0:
                    np.clip(p,-1./DIVISORS[j//2],1./DIVISORS[j//2],out=p)
        frozen = freeze()
        logits = frozen.logits(vx)
        loss = float(-np.log(softmax(logits,axis=1)[np.arange(len(vy)),vy]).mean())
        history.append([epoch+1, loss, float((logits.argmax(1)==vy).mean())])
        if loss < score:
            score, best = loss, frozen
    return best, history
