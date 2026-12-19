"""Contrast lost to a projection versus contrast hidden behind closed ReLU gates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import circular as c
import deep
import obstruction
from run import write


def release_map(h,z):
    """Cancel the inhibitory part of the rank-one prediction of preactivations z."""
    a = np.linalg.svd(h,full_matrices=False)[2][0]
    if a.sum() < 0:
        a = -a
    common = h@a
    b = (common @ z) / max(1e-30, common @ common)
    return np.outer(a,np.maximum(-b,0))


def controlled():
    x,y,p,q = obstruction.problem()
    u,v = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
    g = x@u
    d = x@v
    # Identical initial predictions and hidden activations. Only the pre-gate drive differs.
    for state in ('projected','gated'):
        delta = d if state=='gated' else np.zeros_like(d)
        z = np.column_stack([g,delta-g,-delta-g])
        h = np.maximum(z,0.)
        f = release_map(h,z)
        for name,feedback in [('none',np.zeros_like(f)),('return',f),
                              ('local',f),('tonic',f),('shuffle',f)]:
            for gain in (.5,1.,1.5) if name=='return' else (1.,):
                a = h
                for t in range(1,5):
                    source = h if name=='local' else a
                    drive = source@feedback
                    if name=='tonic':
                        drive = np.broadcast_to(drive.mean(0),drive.shape)
                    if name=='shuffle':
                        drive = np.roll(drive,16,axis=0)
                    a = np.maximum(z+gain*drive,0.)
                    # Three hidden identity maps preserve the nonnegative state.
                    for _ in range(3):
                        a = np.maximum(a@np.eye(3),0.)
                    pred = np.outer(a[:,0],u)-.8*np.outer(a[:,1]-a[:,2],v)
                    yield dict(state=state,arm=name,gain=gain,t=t,
                               risk=np.mean(np.sum((pred-y)**2,axis=1)),
                               slope=(pred@v)@d/(d@d))
    # Original two-unit projection example, including the exact coordinated edit.
    ws = [p.copy() for _ in range(4)]
    for name,net in [('none',ws),('bridge',obstruction.bridge(x,y,ws))]:
        pred = obstruction.layers(x,net)[-1]
        yield dict(state='original',arm=name,gain=1.,t=1,
                   risk=np.mean(np.sum((pred-y)**2,axis=1)),slope=(pred@v)@d/(d@d))


def trial(job):
    scale,seed = job
    x,y,xx,yy,vx,tx,effects = deep.challenge(seed,scale)
    _,base = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    h,_ = deep.forward(xx,base)
    z = xx@base[0][0]+base[0][1]
    f = release_map(h[-1],z)
    maps = {'return':(4,f),'local':(1,release_map(h[0],z)),
            'mean':(0,h[-1].mean(0)@f)}
    rows = []
    for arm,feedback in maps.items():
        for step,net in c.train(xx,yy,base,arm,feedback):
            rows.append(dict(scale=scale,seed=seed,arm=arm,step=step,
                             **c.evaluate(net,feedback,xx,yy,vx,tx,effects)))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    write('controlled.tsv',list(controlled()))
    jobs = [(a,s) for s in range(9501,9521) for a in (1,3,5,10)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i,r in enumerate(pool.map(trial,jobs),1):
            rows.extend(r)
            if i%8==0:
                print(i,len(jobs),flush=True)
    write('release.tsv',rows)
