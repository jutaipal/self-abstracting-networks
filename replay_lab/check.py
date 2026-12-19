"""Fresh noise schedule checks and two distinct kinds of paired changes on digits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import experiment as e
from experiment import HERE, deep
from project import projector,quadratic
import numpy as np

SCHEDULE = {**e.SCHEDULE,'reorder':e.HEAT[[2,1,0,3]],
            'pulse':np.array([0.,0.,0.,np.linalg.norm(e.HEAT)])}


@lru_cache(maxsize=1)
def digits():
    from sklearn.datasets import load_digits
    return load_digits(return_X_y=True)


def digit_data(seed,task):
    rng = np.random.default_rng([seed,300])
    raw,labels = digits()
    train = rng.choice(len(raw)-500,size=128,replace=False)
    x,tx = raw[train]/16.,raw[-500:]/16.
    y,truth = (labels[train]%2)*2.-1,(labels[-500:]%2)*2.-1
    if task=='shift':
        # Natural pixels only. Translate by one column with zero fill.
        grid = x.reshape(-1,8,8)
        left = np.pad(grid[:,:,1:],((0,0),(0,0),(0,1)))
        right = np.pad(grid[:,:,:-1],((0,0),(0,0),(1,0)))
        swaps = np.stack([left,right]).reshape(2,len(x),-1)
        return x,swaps,y,tx,truth
    if task!='tag':
        raise ValueError(task)
    rot = np.linalg.qr(rng.normal(size=(192,192)))[0]
    ids = rng.normal(size=(128,128))
    tags = 5*(ids-ids.mean(0))@rot[64:]/np.sqrt(128)
    clean = x@rot[:64]
    swaps = np.stack([clean+rng.permutation(tags) for _ in range(2)])
    return clean+tags,swaps,y,tx@rot[:64]+tags[rng.integers(128,size=len(tx))],truth


def soft(x,changes):
    d = (changes-x).reshape(-1,x.shape[1])
    g = d.T@d
    return np.linalg.inv(np.eye(g.shape[0])+.25*g/np.mean(np.diag(g)))


def run(job):
    seed,task = job
    is_digit = task in ('shift','tag')
    if is_digit:
        x,changes,y,tx,truth = digit_data(seed,task)
    else:
        x,changes,y,_,_,tx,truth,rare = e.data(seed,task)
    xx = np.vstack([x,*changes])
    yy = np.tile(y,3)
    _,base = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    q = projector(x,changes)
    axes,_ = e.geometry(xx,base,seed)
    rows = []
    def record(name,out):
        err = (out-truth)**2
        result = dict(seed=seed,task=task,arm=name,mse=err.mean(),
                      rare='' if is_digit else err[rare].mean(),
                      accuracy=np.mean((out>0)==(truth>0)) if is_digit else '',
                      rank=round(np.trace(q)))
        rows.append(result)
    def train(name,p=None,initial=False,gain=None,sched='cold',mode='activity'):
        net = deepcopy(base)
        if initial:
            net[0][0][:] = p@net[0][0]
        if gain is not None:
            draws = np.random.default_rng([seed,173]).normal(size=(4,len(xx),deep.WIDTH))
            z = xx@net[0][0]+net[0][1]
            draws *= np.sqrt(np.mean(z*z)/np.mean(draws*draws,axis=(1,2),keepdims=True))
        for j in range(4):
            net = e.train_block(net,xx,yy)
            if p is not None:
                net[0][0][:] = p@net[0][0]
            if gain is not None:
                noise = draws[j]*SCHEDULE[sched][j]
                e.update(net,xx,yy,axes[mode],gain,noise,'iterate')
        record(name,deep.forward(tx,net)[1])
    train('train')
    train('after',q)
    train('all',q,True)
    if is_digit:
        record('base',deep.forward(tx,base)[1])
        s = soft(x,changes)
        train('soft',s)
        record('quadratic_raw',quadratic(xx,yy,tx))
        record('quadratic_soft',quadratic(xx@s,yy,tx@s))
        if np.trace(q)>.5 and np.mean(np.var(x@q,axis=0))>1e-12:
            record('quadratic',quadratic(x@q,y,tx@q))
        else:
            record('quadratic',np.full(len(tx),y.mean()))
        # Raw augmentation is the reference for translations. Exact projection for tags.
        mat = q if task=='tag' else None
    else:
        mat = q
    for g in (0.,1.5):
        for sched in SCHEDULE:
            train(f'g{g:g}_{sched}',mat,mat is not None,g,sched)
    for mode in ('bifan','permuted','rewired'):
        train(mode,mat,mat is not None,1.5,'up',mode)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--seeds',type=int,default=24)
    p.add_argument('--first',type=int,default=12201)
    p.add_argument('--out',type=Path,default=HERE/'check.tsv')
    a = p.parse_args()
    jobs = [(s,t) for s in range(a.first,a.first+a.seeds) for t in (*e.TASKS,'tag','shift')]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i,batch in enumerate(pool.map(run,jobs),1):
            rows.extend(batch)
            if i%5==0 or i==len(jobs):
                print(i,len(jobs),flush=True)
                e.save(a.out,rows)
