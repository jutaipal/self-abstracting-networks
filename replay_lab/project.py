"""A paired invariance edit inside W1, and a residual learned next to the rule."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import experiment as e
import numpy as np
from experiment import deep, HERE, TASKS


def projector(x,changes):
    d = (changes-x).reshape(-1,x.shape[1])
    _,s,v = np.linalg.svd(d,full_matrices=False)
    axes = v[s>1e-9*s[0]]
    return np.eye(d.shape[1])-axes.T@axes


def quadratic(x,targets,test,pen=.10):
    """Centred degree-two kernel ridge with an unpenalised intercept."""
    m = x.mean(0)
    x,xt = x-m,test-m
    scale = np.sum(x*x)/len(x)
    k = (1+x@x.T/scale)**2
    kt = (1+xt@x.T/scale)**2
    def center(a):
        return a-a.mean(1,keepdims=True)-k.mean(0)+k.mean()
    gram = center(k)
    reg = pen*np.trace(gram)/len(x)
    return targets.mean(0)+center(kt)@np.linalg.solve(
        gram+reg*np.eye(len(x)),targets-targets.mean(0))


def run(job):
    seed,task = job
    x,changes,y,vx,vy,tx,truth,rare = e.data(seed,task)
    xx,yy = np.vstack((x,*changes)),np.tile(y,3)
    test = np.vstack([vx,tx])
    _,base = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    pred = deep.forward(x,base)[1]
    rule = e.compile_rules(x,changes,base[0][0],pred,seed)
    c,direct = rule(xx),rule(test)
    q = projector(x,changes)
    axes,_ = e.geometry(xx,base,seed)
    draws = np.random.default_rng([seed,173]).normal(size=(4,len(xx),deep.WIDTH))
    z = xx@q@base[0][0]+base[0][1]
    draws *= np.sqrt(np.mean(z*z)/np.mean(draws*draws,axis=(1,2),keepdims=True))
    rows = []
    def record(name,out):
        w = e.mix_weight(out[:len(vy)],direct[:len(vy)],vy)
        err = out[len(vy):]-truth
        combined = err+w*(direct[len(vy):]-out[len(vy):])
        rows.append(dict(seed=seed,task=task,arm=name,mse=np.mean(err**2),
                         rare=np.mean(err[rare]**2),ordinary=np.mean(err[~rare]**2),
                         validation=np.mean((out[:len(vy)]-vy)**2),matrix_weight=w,
                         blend=np.mean(combined**2),blend_rare=np.mean(combined[rare]**2),
                         rank=round(np.trace(q)),clauses=len(rule.clauses)))
    record('direct',direct)
    record('one_edit',deep.forward(test@q,base)[1])
    record('quadratic_raw',quadratic(xx,yy,test))
    out = quadratic(x@q,np.stack((y,y-c[:len(y)]),axis=1),test@q)
    record('quadratic',out[:,0])
    record('residual_quadratic',direct+out[:,1])

    def train(name,when='none',residual=False,reset=False,gain=None,sched='cold',
              steps=4,mode='activity',target_rule=False):
        net = deepcopy(base)
        if residual or reset:
            for p in net[-1]:
                p[:] = 0.
        target = yy-c if residual else yy
        def project():
            net[0][0][:] = q@net[0][0]
        if when in ('first','bookends','all'):
            project()
        for j in range(steps):
            net = e.train_block(net,xx,target)
            if when in ('after','all'):
                project()
            if gain is not None:
                noise = draws[j]*e.SCHEDULE[sched][j]
                e.update(net,xx,c if target_rule else target,axes[mode],gain,noise,'iterate')
        if when in ('last','bookends'):
            project()
        out = deep.forward(test,net)[1]
        record(name,direct+out if residual else out)
    train('train')
    for when in ('first','last','bookends','after','all'):
        train('project_'+when,when)
    train('reset','all',reset=True)
    train('residual_raw',residual=True)
    train('residual','all',residual=True)
    train('train_long',steps=16)
    train('project_long','all',steps=16)
    for case in ('full','residual','matrix'):
        for gain,sched in [(0,'cold'),(1.5,'cold'),(1.5,'up'),(1.5,'flat'),(1.5,'down')]:
            train(f'{case}_{gain:g}_{sched}','all',case=='residual',gain=gain,
                  sched=sched,target_rule=case=='matrix')
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=24)
    p.add_argument('--first',type=int,default=12101)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path,default=HERE/'projection.tsv')
    a = p.parse_args()
    jobs = [(s,t) for s in range(a.first,a.first+a.seeds) for t in TASKS]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i,batch in enumerate(pool.map(run,jobs),1):
            rows.extend(batch)
            if i%6==0 or i==len(jobs):
                print(i,len(jobs),flush=True)
                e.save(a.out,rows)
