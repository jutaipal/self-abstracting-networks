"""Tied feedback on the exact 80 four-layer starts in deep.py. CPU, float64."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import deep
from run import write

ARMS = ('ff','tonic','adjacent','shuffle','rank1','long','detached','signed')
D = 4


def calibrate(x, net, seed, gain=.15):
    """No labels. Use training views only. Freeze return maps after calibration."""
    h,_ = deep.forward(x,net)
    _,links = deep.pair_stats(h)
    z = x @ net[0][0] + net[0][1]
    rms = lambda a: np.sqrt(np.mean(a*a))
    result = {'ff': (0,None)}
    f = np.maximum(0,links[0,3].T)
    u,s,v = np.linalg.svd(f,full_matrices=False)
    shuffled = np.random.default_rng(seed+83001).permutation(f,axis=0)
    for kind,src,matrix in [('long',4,f),('adjacent',2,np.maximum(0,links[0,1].T)),
                            ('shuffle',4,shuffled),('rank1',4,(u[:,:1]*s[:1])@v[:1]),
                            ('signed',4,links[0,3].T)]:
        scale = gain*rms(z)/max(rms(h[src-1]@matrix),1e-12)
        result[kind] = src,matrix*scale
    result['detached'] = result['long']
    result['tonic'] = 0,h[-1].mean(0)@result['long'][1]
    return result


def sweep(x,net,feedback,repeats=1):
    src,f = feedback
    z = x@net[0][0]+net[0][1]
    shift = 0. if src or f is None else f
    sweeps = []
    for i in range((repeats if src else 0)+1):
        h = [x,np.maximum(z+shift,0.)]
        for j in range(1,src if i<repeats and src else D):
            h.append(np.maximum(h[-1]@net[j][0]+net[j][1],0.))
        sweeps.append(h)
        if src and i<repeats:
            shift = h[-1]@f
    return sweeps,(h[-1]@net[-1][0]+net[-1][1]).ravel()


def gradients(x,y,net,feedback,detach=False):
    """Backpropagate through the second sweep, accumulating tied first-pass gradients."""
    paths,p = sweep(x,net,feedback)
    e = (p-y)[:,None]/len(x)
    grad = [None]*(2*D)+[paths[-1][-1].T@e,e.sum(0)]
    e = e@net[-1][0].T
    for k,h in enumerate(reversed(paths)):
        if k:
            if detach:
                break
            e = e@feedback[1].T
        for j in reversed(range(len(h)-1)):
            e *= h[j+1]>0
            dw,db = h[j].T@e,e.sum(0)
            if k:
                grad[2*j] += dw
                grad[2*j+1] += db
            else:
                grad[2*j:2*j+2] = [dw,db]
            if j:
                e = e@net[j][0].T
    return grad


def train(x,y,base,arm,feedback):
    net = [(w.copy(),b.copy()) for w,b in base]
    params = [p for layer in net for p in layer]
    a,b = [[np.zeros_like(p) for p in params] for _ in range(2)]
    yield 0,net
    for t in range(1,513 if arm=='ff' else 257):
        grad = gradients(x,y,net,feedback,arm=='detached')
        for p,g,m,v in zip(params,grad,a,b):
            m[:] = .9*m+.1*g
            v[:] = .999*v+.001*g*g
            p -= .002*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        if t in (32,64,256,512):
            yield t,net


def evaluate(net,feedback,xx,yy,vx,tx,effects,repeats=1):
    _,fit = sweep(xx,net,feedback,repeats)
    _,valid = sweep(vx,net,feedback,repeats)
    paths,p = sweep(tx,net,feedback,repeats)
    h = paths[-1][1]
    off = deep.forward(tx,net)[1]
    h0 = np.maximum(tx@net[0][0]+net[0][1],0.)
    err = (p-effects@[2.,-3.])**2
    rare = effects[:,1]>0
    return dict(fit=np.mean((fit-yy)**2),valid=np.mean((valid-yy[:len(vx)])**2),
                **deep.metrics(p,effects),rare=err[rare].mean(),
                opened=np.mean((h>0)&(h0==0)),cut_risk=deep.metrics(off,effects)['risk'])


def trial(job):
    scale,seed = job
    x,y,xx,yy,vx,tx,effects = deep.challenge(seed,scale)
    _,base = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    maps = calibrate(xx,base,seed)
    rows,grid = [],[]
    for arm in ARMS:
        for step,net in train(xx,yy,base,arm,maps[arm]):
            rows.append(dict(scale=scale,seed=seed,arm=arm,step=step,
                             **evaluate(net,maps[arm],xx,yy,vx,tx,effects)))
    # Frozen inference. Each alternative is fixed before looking at test labels.
    for arm in ('long','signed','adjacent','shuffle','rank1','tonic'):
        src,f = maps[arm]
        for gain in (-.15,.05,.15,.30):
            for rounds in ((1,3) if src else (1,)):
                vals = evaluate(base,(src,f*(gain/.15)),xx,yy,vx,tx,effects,rounds)
                grid.append(dict(scale=scale,seed=seed,arm=arm,gain=gain,rounds=rounds,**vals))
    return rows,grid


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--first',type=int,default=9501)
    parser.add_argument('--count',type=int,default=20)
    parser.add_argument('--prefix',default='circular')
    args = parser.parse_args()
    jobs = [(a,s) for s in range(args.first,args.first+args.count) for a in (1,3,5,10)]
    rows,grid = [],[]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,(a,b) in enumerate(pool.map(trial,jobs),1):
            rows.extend(a)
            grid.extend(b)
            if i%8==0:
                print(i,len(jobs),flush=True)
    write(args.prefix+'.tsv',rows)
    write(args.prefix+'_frozen.tsv',grid)
