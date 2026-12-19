"""Compress an entire downstream subnetwork into a linear term and a few hinges."""
import study
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import deep
import mine

GRID = np.array([.025,.05,.10,.20,.30,.40,.50,.60,.70,.80,.90,.95,.975])
SEEDS = range(19201,19217)


def centre(a):
    return a-a.mean(axis=0)


def path_matrix(net, record, cut):
    """For each sample, signed sum of products along all open downstream paths."""
    _, pre, _ = record
    z = (pre[-1]>0)*net[-1][0][:,0]
    for k in range(len(pre)-1,cut,-1):
        z = z@net[k][0].T
        if k > cut+1:
            z *= pre[k-1]>0
    return z


def axes(h, net, record, cut, seed):
    x = centre(h)
    j = path_matrix(net,record,cut)
    gates = centre((np.hstack(record[0][cut+1:])>0).astype(float))
    xy = centre(record[2])
    gen = np.random.default_rng([seed,cut+1,113])
    raw = gen.normal(size=(x.shape[1],4))
    c = x.T@gates
    def eig(m):
        w,v = np.linalg.eigh(m)
        return v[:, np.argsort(-abs(w))[:4]]
    return dict(paths=eig(centre(j).T@centre(j)), activation=eig(x.T@x),
                cofire=eig(c@c.T), output=eig((x.T*xy)@x),
                random=np.linalg.qr(raw)[0])


def basis(matrix):
    u,s,_ = np.linalg.svd(matrix,full_matrices=False)
    return u[:,s>1.e-9*s[0]]


def choose(h, y, directions, limit=4):
    """First fit an affine path. Add up to four hinges by partial regression."""
    design = np.column_stack([np.ones(len(h)),h])
    proj = basis(design)
    residual = y-proj@(proj.T@y)
    options = []
    if directions is not None:
        z = h@directions
        theta = np.quantile(z,GRID,axis=0)
        bank = np.maximum(z[:,None,:]-theta[None,:,:],0.).reshape(len(h),-1)
        rest = bank-proj@(proj.T@bank)
        available = np.ones(bank.shape[1],bool)
    yield design, np.linalg.lstsq(design,y,rcond=1.e-9)[0], ()
    if directions is None:
        return
    for _ in range(limit):
        denom = np.sum(rest*rest,axis=0)
        valid = (denom>1.e-12) & available
        gains = np.where(valid,(rest.T@residual)**2/np.maximum(denom,1.e-12),-1.)
        j = int(gains.argmax())
        if gains[j]<0:
            break
        q = rest[:,j]/np.sqrt(denom[j])
        rest -= q[:,None]*(q@rest)[None,:]
        residual -= q*(q@residual)
        available[j] = False
        i,k = divmod(j,directions.shape[1])
        options.append((directions[:,k],theta[i,k]))
        design = np.column_stack([design,bank[:,j]])
        yield design, np.linalg.lstsq(design,y,rcond=1.e-9)[0], tuple(options)


def apply(h, coef, options):
    features = [np.ones(len(h)), h]+[np.maximum(h@v-b,0.) for v,b in options]
    return np.column_stack(features)@coef


def metrics(pred, base, truth, groups):
    err = (truth-pred)**2
    c = np.linalg.lstsq(groups-[.25,.0625], centre(pred), rcond=None)[0]
    return dict(mse=err.mean(),rare=err[groups[:,1]].mean(),
                distortion=np.mean((base-pred)**2),relative=np.mean((base-pred)**2)/np.var(base),
                parent=c[0]/2,exception=-c[1]/3)


def run(job):
    seed,task = job
    x,y,xt,truth,groups = study.data(seed,task)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(256,),.004))
    train = mine.trace(x,net)
    test = mine.trace(xt,net)
    rows = []
    def add(layer,method,count,values):
        rows.append(dict(seed=seed,task=task,layer=layer,method=method,hinges=count,
                         **metrics(values,test[2],truth,groups)))
    add(4,'original',0,test[2])
    for cut in (-1,0,1,2):
        h = train[0][cut] if cut>=0 else x
        ht = test[0][cut] if cut>=0 else xt
        candidates = axes(h,net,train,cut,seed)
        for method,dirs in candidates.items():
            for a,coef,options in choose(h,train[2],dirs):
                count = len(options)
                if count in (1,2,4) or (count==0 and method=='paths'):
                    add(cut+1,method if count else 'linear',count,apply(ht,coef,options))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    jobs=[(i,t) for i in SEEDS for t in study.TASKS]
    with ProcessPoolExecutor(args.workers) as pool:
        study.write('complement.tsv',[r for group in pool.map(run,jobs) for r in group])
