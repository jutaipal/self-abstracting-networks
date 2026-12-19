"""Exploratory follow-up. Recover a two-dimensional rule space from two output moments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import study
import deep
import mine
import complement as c
import numpy as np


def plane(x, y, mode='both', power=0):
    z = c.centre(x)
    y = c.centre(y)
    moments = z.T@np.column_stack([y,c.centre(y*y)])
    if mode=='first':
        moments = moments[:,:1]
    elif mode=='pca':
        moments = np.linalg.eigh(z.T@z)[1][:,-2:]
    elif mode=='first_pca':
        moments[:,1] = np.linalg.eigh(z.T@z)[1][:,-1]
    elif mode!='both':
        raise ValueError(mode)
    for _ in range(power):
        moments = z.T@(z@moments)/len(z)
    r,t = np.linalg.qr(moments)
    if abs(t[0,0])<1.e-12:
        return r[:,:0]
    if len(t)>1 and abs(t[1,1])<1.e-10:
        return r[:,:1]
    return r


def gates(x, y, space):
    """Search singles and pairs by their centred two-by-two Gram matrices."""
    n = len(x)
    best = (np.empty((x.shape[1],0)),np.empty(0),np.array([y.mean()]))
    if not space.size:
        return best
    if space.shape[1]==1:
        directions = space
    else:
        angle = np.arange(20)*np.pi/20
        directions = space@np.stack([np.cos(angle),np.sin(angle)])
    z = x@directions
    cuts = z.mean(0) + np.linspace(-2.75,2.75,23)[:,None]*z.std(0)
    bits = (z[:,None,:]>cuts).reshape(n,-1)
    count = bits.sum(0)
    kept = np.flatnonzero((count>=8)&(count<=n-8))
    if not len(kept):
        return best
    g = c.centre(bits[:,kept].astype(float))
    h = g/np.linalg.norm(g,axis=0)
    centred = c.centre(y)
    total = centred@centred
    corr = h.T@centred
    gram = h.T@h
    det = 1-gram*gram
    numer = corr[:,None]**2+corr[None,:]**2-2*gram*np.outer(corr,corr)
    gain = np.divide(numer,det,out=np.full_like(gram,-np.inf),where=det>1.e-8)
    one = int(np.argmax(corr*corr))
    two = np.unravel_index(np.argmax(gain),gain.shape)
    cost = lambda v,k: n*np.log(max((total-v)/n,1.e-12))+k*(np.log(n)+2*np.log(len(kept)))
    chosen = min([(cost(0.,0),[]),(cost(corr[one]**2,1),[one]),
                  (cost(gain[two],2),list(two))],key=lambda a:a[0])[1]
    if not chosen:
        return best
    index = kept[chosen]
    d = directions[:,index%directions.shape[1]]
    b = cuts.ravel()[index]
    design = np.column_stack([np.ones(n), x@d>b])
    return d,b,np.linalg.lstsq(design,y,rcond=None)[0]


def predict(x, rule):
    d,b,w = rule
    bits = x@d>b
    return np.column_stack([np.ones(len(x)),bits])@w, bits


def matching(bits,events):
    if not bits.shape[1]:
        return 0.,0.
    # Orient gates and match outputs for evaluation only. One gate per mechanism.
    m = np.abs(mine.correlations(bits,events))
    if m.shape[0]==1:
        return (m[0,0],0.) if m[0,0]>=m[0,1] else (0.,m[0,1])
    return (m[0,0],m[1,1]) if m.trace()>=m[::-1].trace() else (m[1,0],m[0,1])


def run(pair):
    seed,task = pair
    x,y,xt,truth,ev = study.data(seed,task)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(256,),.004))
    train,test = mine.trace(x,net),mine.trace(xt,net)
    rows = []
    def add(layer,name,p,mask=None):
        a,b = matching(mask,ev) if mask is not None else (np.nan,np.nan)
        rows.append(dict(seed=seed,task=task,layer=layer,method=name,
                         gates=-1 if mask is None else mask.shape[1],
                         match_parent=a,match_exception=b,
                         **c.metrics(p,test[2],truth,ev)))
    add(4,'original',test[2])
    for cut in (-1,0,1,2):
        h = train[0][cut] if cut>=0 else x
        ht = test[0][cut] if cut>=0 else xt
        for method,mode,power in [('first','first',0),('first_pca','first_pca',0),
                                  ('pca','pca',0),('both','both',0),('both_power','both',2)]:
            basis = plane(h,train[2],mode,power)
            model = gates(h,train[2],basis)
            add(cut+1,method,*predict(ht,model))
        if cut==-1:
            for p in (0,2):
                model = gates(x,y,plane(x,y,power=p))
                add(0,'labels' if p==0 else 'labels_power',*predict(xt,model))
        if cut in (-1,1):
            bank = c.axes(h,net,train,cut,seed)
            for method in ('paths','output','cofire'):
                a,b,options = list(c.choose(h,train[2],bank[method]))[-1]
                add(cut+1,method,c.apply(ht,b,options))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    jobs=[(i,t) for i in range(19301,19317) for t in study.TASKS]
    with ProcessPoolExecutor(args.workers) as pool:
        study.write('levels.tsv',[r for rows in pool.map(run,jobs) for r in rows])
