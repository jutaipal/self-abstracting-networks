"""Check whether a network or feedback is necessary for a useful residual correction."""
import argparse
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import experiment as e
from experiment import HERE, deep
import numpy as np
from project import projector,quadratic
from gradient import block


def run(job):
    seed,task = job
    x,changes,y,vx,vy,tx,truth,rare = e.data(seed,task)
    xx,yy = np.vstack([x,*changes]),np.tile(y,3)
    q = projector(x,changes)
    test = np.vstack((vx,tx))
    rows = []
    def add(name,direct,residual):
        out = direct+residual
        w = e.mix_weight(out[:len(vy)],direct[:len(vy)],vy)
        err = out[len(vy):]-truth
        corrected = err-w*residual[len(vy):]
        rows.append(dict(seed=seed,task=task,arm=name,mse=np.mean(err**2),
                         rare=np.mean(err[rare]**2),ordinary=np.mean(err[~rare]**2),
                         validation=np.mean((out[:len(vy)]-vy)**2),matrix_weight=w,
                         blend=np.mean(corrected**2),blend_rare=np.mean(corrected[rare]**2)))
    def fit(name,w,p):
        circuit = e.compile_rules(x,changes,w,p,seed)
        c,direct = circuit(xx),circuit(test)
        add(name+'_direct',direct,np.zeros_like(direct))
        kr = quadratic(x@q,y-c[:len(y)],test@q)
        add(name+'_quadratic',direct,kr)
        return c,direct
    fit('input',np.eye(x.shape[1]),y)
    _,base = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    c,direct = fit('net',base[0][0],deep.forward(x,base)[1])
    u = e.sl.parameters(xx,base)[0]
    draws = np.random.default_rng([seed,173]).normal(size=(4,len(xx),deep.WIDTH))
    z = xx@q@base[0][0]+base[0][1]
    draws *= np.sqrt(np.mean(z*z)/np.mean(draws*draws,axis=(1,2),keepdims=True))
    for gain in (0.,.5,1.5):
        for sched in ('cold','up','flat','down'):
            net = deepcopy(base)
            for p in net[-1]:
                p[:] = 0.
            net[0][0][:] = q@net[0][0]
            for j in range(4):
                net = block(net,xx,yy-c,u,gain,draws[j]*e.SCHEDULE[sched][j])
                net[0][0][:] = q@net[0][0]
            add(f'g{gain:g}_{sched}',direct,deep.forward(test,net)[1])
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--seeds',type=int,default=24)
    p.add_argument('--first',type=int,default=12501)
    p.add_argument('--out',type=Path,default=HERE/'residual.tsv')
    a = p.parse_args()
    jobs = [(s,t) for s in range(a.first,a.first+a.seeds) for t in e.TASKS]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i,batch in enumerate(pool.map(run,jobs),1):
            rows.extend(batch)
            if i%6==0 or i==len(jobs):
                print(i,len(jobs),flush=True)
                e.save(a.out,rows)
