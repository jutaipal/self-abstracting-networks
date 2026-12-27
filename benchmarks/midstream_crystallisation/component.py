"""Independent prediction checks after a train-only proposal. See COMPONENTS.md."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from run import world, LR, RIDGE, N, SCALE, PULL, LENGTH

FORK = 178
STEPS = (214, 316, 562, 1000)
FIELDS = 'seed step arm all rare other shared novel spurious'.split()


def proposal(g, train, bank):
    # Same integrated Gaussian score as run.discover, without reading check labels.
    L, H = bank
    T = L[:,:,None]*H[:,None,:]
    d = (T*g).sum((1,2))
    e = (T*T*train).sum((1,2))
    s = np.mean(g[train]**2)
    j = np.argmax(d*d/(s*(e + s/SCALE**4))-np.log1p(e*SCALE**4/s))
    return L[j], np.sign(d[j])*H[j]


def candidates(y, train, bank, wrong, rng, l1=0.):
    """Train all shadow networks, never seeing check or test outcomes."""
    assert np.all(y[~train] == 0)
    # base, SVD, related pull, shuffled pull, related initialisation
    k = 5
    a,b,u,v,p,q = np.zeros((6,k,N))
    U,V = [np.repeat(rng.normal(0,.12,(1,N,2)),k,axis=0) for _ in range(2)]
    for t in range(max(STEPS)+1):
        pred = a[:,:,None]+b[:,None,:]+U@V.transpose(0,2,1)+u[:,:,None]*v[:,None,:]
        if t in STEPS:
            yield t, pred.copy(), template.copy(), fork.copy()
        if t == max(STEPS):
            break
        g = (y-pred)*train
        if t == FORK:
            assert np.all(pred == pred[0])
            fork = pred[0].copy()
            p[1] = np.linalg.svd(g[0])[0][:,0]
            p[2], q[2] = proposal(g[0],train,bank)
            p[3], q[3] = proposal(g[0],train,wrong)
            template = np.outer(p[2],q[2])
            p[4] = p[2]
            p *= SCALE
            q *= SCALE
            u[:] = p
            assert not np.any(u[:,:,None]*v[:,None,:])
        G = g*(N/train.sum())
        GT = G.transpose(0,2,1)
        a += LR*(G.sum(2)-RIDGE*a)
        b += LR*(G.sum(1)-RIDGE*b)
        dU = G@V-RIDGE*U
        V += LR*(GT@U-RIDGE*V)
        U += LR*dU
        du = (G@v[:,:,None])[:,:,0]-RIDGE*u
        dv = (GT@u[:,:,None])[:,:,0]-RIDGE*v
        if FORK <= t < FORK+LENGTH:
            du[2:4] += PULL*(p[2:4]-u[2:4])
            dv[2:4] += PULL*(q[2:4]-v[2:4])
        u += LR*du
        v += LR*dv
        if l1 and t >= FORK+LENGTH:
            # Proximal L1 step on the new factors only. Zero entries can regrow.
            for factor in (u,v):
                factor[:] = np.sign(factor)*np.maximum(abs(factor)-LR*l1,0.)


def calibrate(base, candidate, check, y, order):
    """Estimate a common scale, then allow row/column evidence to veto locally."""
    r = np.where(check, y-base, 0.)
    d = candidate-base
    alpha = np.clip((r*d).sum()/max(1e-15, (d[check]**2).sum()),0.,1.)
    z = d*alpha
    noise = max(1e-12, np.mean((r[check]-z[check])**2))
    evidence = np.where(check, z*(r-.5*z)/noise, 0.)
    # Soft veto, relative to 4:1 starting odds in favour of keeping an endpoint.
    def keep(s):
        return np.minimum(1.,1.25/(1+.25*np.exp(np.clip(-s,-50,50))))
    rows, cols = keep(evidence.sum(1)), keep(evidence.sum(0))
    local = z*np.outer(rows,cols)
    norm = np.linalg.norm(local)
    def same_size(change):
        return base + change*(norm/max(np.linalg.norm(change),1e-15))
    scrambled = z*np.outer(rows[order[0]],cols[order[1]])
    return dict(global_scale=base+z, local=base+local, matched=same_size(z),
                scrambled=same_size(scrambled))


def predict(pred, template, fork, check, y, order):
    assert np.all(y[~check] == 0)
    base, svd, raw, wrong, init = pred
    r = (y-fork)[check]
    evidence = r@template[check]
    threshold = 2*np.linalg.norm(template[check])*np.sqrt(np.mean(r*r))
    out = dict(base=base,svd=svd,raw=raw,pull=raw if evidence>0 else svd,
               init=init if evidence>0 else svd,strict=raw if evidence>threshold else base)
    out.update(calibrate(base,raw,check,y,order))
    for key, model in [('svd',svd),('wrong',wrong),('init',init)]:
        out[key+'_local'] = calibrate(base,model,check,y,order)['local']
    return out


def masks(test, block, source):
    target = block != 0
    return [test, test & target, test & ~target, test & target & source,
            test & target & ~source, test & ~target & source]


def evaluate(spec, policy=predict, poison=False, l1=0.):
    seed,kind = spec
    y,train,check,test,truth,block,bank,wrong,_,rng,source = world(seed,512,kind)
    perm = np.random.default_rng([8801,seed])
    order = perm.permutation(N),perm.permutation(N)
    if poison:
        y[test] = np.nan
    regions = masks(test,block,source)
    records = []
    for t, pred, template, fork in candidates(np.where(train,y,0.),train,bank,wrong,rng,l1):
        outputs = policy(pred,template,fork,check,np.where(check,y,0.),order)
        errors = np.stack(list(outputs.values()))-truth
        assert np.isfinite(errors).all()
        vals = [np.sqrt((errors[:,m]**2).mean(1)) if m.any()
                else np.full(len(outputs), np.nan) for m in regions]
        for name, row in zip(outputs,zip(*vals)):
            records.append((seed,t,name,*('%.8g'%v if np.isfinite(v) else 'NA' for v in row)))
    return records


def write_batch(folder, first, count, worker, kinds):
    dest = Path(folder)
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for kind in kinds:
            with (dest/(kind+'.tsv')).open('w') as f:
                w = csv.writer(f,delimiter='\t',lineterminator='\n')
                w.writerow(FIELDS)
                for records in pool.map(worker,[(seed,kind) for seed in range(first,first+count)]):
                    w.writerows(records)
                    f.flush()
            print(folder,kind,flush=True)


if __name__ == '__main__':
    write_batch('components',74101,24,evaluate,['weak','signal','null','perm'])
