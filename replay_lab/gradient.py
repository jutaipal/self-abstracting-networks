"""Same optimiser, no ridge readout. Test an input-only check before projection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import experiment as e
from experiment import HERE,deep
import numpy as np
from check import digit_data, SCHEDULE,projector


def retention(x,changes,q):
    v = np.stack([x,*changes])
    v -= v.mean(1,keepdims=True)
    n = len(v)
    cross = sum((v[i]*v[j]).sum() for i in range(n) for j in range(i))*2/(n*(n-1))
    return np.sum((v[0]@q)**2)/cross if cross>1e-10 else 0.


def block(net,xx,y,u,gain,noise):
    """Four regular steps, four with a detached activation offset. Eight shared Adam steps."""
    net = [(a.copy(),b.copy()) for a,b in net]
    params = [item for pair in net for item in pair]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for step in range(1,9):
        h = [xx]
        for j,(w,b) in enumerate(net[:-1]):
            z = h[-1]@w+b
            if j==0 and step>4:
                z += noise
                if gain:
                    z += e.shift(z,u,gain,'iterate')[:,None]*u
            h.append(np.maximum(z,0.))
        out = h[-1]@net[-1][0]+net[-1][1]
        back = (out-y[:,None])/len(y)
        grads = [None]*len(params)
        for j in range(len(net)-1,-1,-1):
            grads[2*j:2*j+2] = [h[j].T@back,back.sum(0)]
            if j:
                back = (back@net[j][0].T)*(h[j]>0)
        for i,grad in enumerate(grads):
            m[i] = .9*m[i]+.1*grad
            v[i] = .999*v[i]+.001*grad*grad
            params[i] -= .002*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1.e-8)
    return net


def run(job):
    seed,task = job
    is_digit = task in ('tag','shift','vertical')
    if is_digit:
        x,changes,y,tx,truth = digit_data(seed,'shift' if task=='vertical' else task)
        if task=='vertical':
            grid = x.reshape(-1,8,8)
            a = np.pad(grid[:,1:],((0,0),(0,1),(0,0)))
            b = np.pad(grid[:,:-1],((0,0),(1,0),(0,0)))
            changes = np.stack([a,b]).reshape(2,len(x),-1)
    else:
        x,changes,y,_,_,tx,truth,rare = e.data(seed,task)
    xx,yy = np.vstack([x,*changes]),np.tile(y,3)
    _,base = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    q = projector(x,changes)
    ratio = retention(x,changes,q)
    u = e.sl.parameters(xx,base)[0]
    draws = np.random.default_rng([seed,173]).normal(size=(4,len(xx),deep.WIDTH))
    z = xx@base[0][0]+base[0][1]
    draws *= np.sqrt(np.mean(z*z)/np.mean(draws*draws,axis=(1,2),keepdims=True))
    rows = []
    def train(name,project,gain=0.,sched='cold'):
        net = base
        for j in range(4):
            net = block(net,xx,yy,u,gain,draws[j]*SCHEDULE[sched][j])
            if project:
                net[0][0][:] = q@net[0][0]
        out = deep.forward(tx,net)[1]
        err = (out-truth)**2
        rows.append(dict(seed=seed,task=task,arm=name,mse=err.mean(),
                         rare='' if is_digit else err[rare].mean(),
                         accuracy=np.mean((out>0)==(truth>0)) if is_digit else '',
                         rank=round(np.trace(q)),retained=ratio,projected=int(project)))
    train('train',False)
    train('after',True)
    # Post hoc screen developed after examining earlier data. No labels.
    use = bool(ratio>=.8)
    for gain in (0.,.5,1.5):
        for sched in ('cold','up','flat','down','pulse','reorder'):
            if gain==.5 and sched not in ('up','cold'):
                continue
            train(f'g{gain:g}_{sched}',use,gain,sched)
    for gain in (0.,1.5):
        for sched in ('up','cold'):
            if not gain and sched=='cold':
                continue
            train(f'raw{gain:g}_{sched}',False,gain,sched)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--seeds',type=int,default=24)
    p.add_argument('--first',type=int,default=12401)
    p.add_argument('--out',type=Path,default=HERE/'gradient.tsv')
    a = p.parse_args()
    jobs = [(s,t) for s in range(a.first,a.first+a.seeds)
            for t in (*e.TASKS,'tag','shift','vertical')]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i,batch in enumerate(pool.map(run,jobs),1):
            rows.extend(batch)
            if i%6==0 or i==len(jobs):
                print(i,len(jobs),flush=True)
                e.save(a.out,rows)
