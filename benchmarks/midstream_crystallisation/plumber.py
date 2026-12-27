"""Fixed-size analytical graph interventions. Run from the midstream benchmark."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from run import world, N, LR, RIDGE as L

ARMS = ('gd','fast','once','refit','random','alternate','kick','curvature','plumber','hybrid')
VISITS = (56,100,140,178,230,280,400,500,680,840)
STEPS = (56,100,178,316,562,1000)
HEADER = 'seed step arm train all rare other signed fp cat severe retain edits neg flat inject'.split()
EVENT = 'seed step arm min_eig gradient mode train_gain'.split()


def weak_axis(U,V):
    # This orthogonal change of hidden coordinates preserves both product and penalty.
    return np.linalg.eigh(U.T@U + V.T@V)[1][:,0]


def hessian(W,g,u,v):
    cross = W*np.outer(u,v)-g
    return np.block([[np.diag(W@(v*v)+L),cross],
                     [cross.T,np.diag(W.T@(u*u)+L)]])


def gain(W,g,u,v,p,q):
    change = np.outer(p,q)-np.outer(u,v)
    return ((g*change).sum()-.5*(W*change**2).sum()
            +.5*L*(u@u+v@v-p@p-q@q))


def line(W,g,u,v,d):
    # Exact change in regularised loss for (u,v) + t*d is a quartic.
    a,b = np.split(d,2)
    A = np.outer(a,v)+np.outer(u,b)
    B = np.outer(a,b)
    c1 = L*(a@u+b@v)-(g*A).sum()
    c2 = .5*((W*A*A).sum()+L*(d@d))-(g*B).sum()
    c3 = (W*A*B).sum()
    c4 = .5*(W*B*B).sum()
    roots = np.roots([4*c4,3*c3,2*c2,c1])
    t = np.r_[0.,roots.real[abs(roots.imag)<1e-8]]
    x = t[np.argmin(t*(c1+t*(c2+t*(c3+t*c4))))]
    return u+x*a,v+x*b


def analytical(W,g,u,v,arm,rng):
    target = g+W*np.outer(u,v)
    if arm=='refit':
        p = u.copy()
    else:
        if arm=='random':
            p = rng.normal(size=u.size)
            p /= np.linalg.norm(p)
        else:
            p = np.linalg.svd(target,full_matrices=False)[0][:,0]
        p = p*np.sqrt(u.size)
    for _ in range(2):
        q = (target.T@p)/(W.T@(p*p)+L)
        p = (target@q)/(W@(q*q)+L)
    # The geometric balance minimises the factor penalty at the same output.
    if np.linalg.norm(p)*np.linalg.norm(q) > 0:
        scale = np.sqrt(np.linalg.norm(q)/np.linalg.norm(p))
        p,q = p*scale,q/scale
    return p,q


def visit(arm,W,g,U,V,rng):
    z = weak_axis(U,V)
    u,v = U@z,V@z
    grad = np.r_[L*u-g@v,L*v-g.T@u]
    norm = np.linalg.norm(grad)
    proposals = []
    eig = None
    if arm in ('once','random','refit','alternate','hybrid'):
        proposals.append(('inject',*analytical(W,g,u,v,arm,rng)))
    if arm in ('kick','curvature','plumber','hybrid'):
        vals,vecs = np.linalg.eigh(hessian(W,g,u,v))
        eig = vals[0]
        direction = None
        if eig < -1e-5:
            direction = vecs[:,0]
            mode = 'neg'
        elif arm!='curvature' and eig < .05*vals[-1] and norm>1e-5:
            # Ill-conditioned local quadratic. Damped Newton direction, exact line.
            direction = -vecs@((vecs.T@grad)/(vals+.01))
            mode = 'flat'
        if direction is not None:
            if arm=='kick':
                direction = rng.normal(size=2*u.size)
            proposals.append((mode,*line(W,g,u,v,direction/np.linalg.norm(direction))))
    best,mode = 1e-10,'none'
    for name,p,q in proposals:
        score = gain(W,g,u,v,p,q)
        if score>best:
            best,mode,P,Q = score,name,p,q
    if mode!='none':
        U += np.outer(P-u,z)
        V += np.outer(Q-v,z)
    return eig,norm,mode,(best if mode!='none' else 0.)


def run(spec, poison=False):
    seed,kind = spec
    y,mask,check,test,truth,block,_,_,_,rng,_ = world(seed,512,'signal' if kind=='dormant' else kind)
    if poison:
        y[~mask] = np.nan
    target = np.where(mask,y,0.)
    W = mask*(N/mask.sum())
    rare = test & (block!=0)
    other = test & ~rare
    assert rare.any()
    k = len(ARMS)
    a,b = np.zeros((2,k,N))
    U,V = [np.repeat(rng.normal(0,.12,(1,N,3)),k,axis=0) for _ in range(2)]
    if kind=='dormant':
        U[:,:,2] = V[:,:,2] = 0.
    # Additional plain GD comparator with twice the learning rate.
    lr = np.full((k,1),LR)
    lr[ARMS.index('fast')] *= 2
    rows,events = [],[]
    counts = np.zeros((k,3),int)
    random = [np.random.default_rng([seed,932,i]) for i in range(k)]
    old = None
    for t in range(1001):
        pred = a[:,:,None]+b[:,None,:]+U@V.transpose(0,2,1)
        g = W*(target-pred)
        if t in STEPS:
            assert np.isfinite(pred).all()
            err = pred-truth
            loss = .5*((W*(target-pred)**2).sum((1,2))+L*((U**2+V**2).sum((1,2))
                      +(a*a+b*b).sum(1)))
            half = .25 if kind=='weak' else .8
            correct = abs(err[:,rare])<=half
            retain = np.full(k,np.nan)
            if old is not None:
                np.divide((old & correct).sum(1),old.sum(1),out=retain,where=old.sum(1)>0)
            old = correct
            # Known bulk is used for evaluation only. Null and shuffled are diagnostics.
            signal = err if kind=='null' else err+block
            signed = ((signal[:,rare]*np.sign(block[rare]))>=half).mean(1)
            fp = (abs(err[:,other])>=half).mean(1)
            metrics = [loss, *(np.sqrt((err[:,m]**2).mean(1)) for m in (test,rare,other)),
                       signed,fp,(abs(err[:,test])>1.6).mean(1),
                       np.maximum(abs(err[:,test])-1.6,0).mean(1),retain]
            for i,name in enumerate(ARMS):
                rows.append((seed,t,name,*('%.7g'%m[i] if np.isfinite(m[i]) else 'NA'
                        for m in metrics),counts[i].sum(),*counts[i]))
        if t==1000:
            break
        if t in VISITS:
            for i,name in enumerate(ARMS):
                if name in ('gd','fast') or (name=='once' and t!=178):
                    continue
                eig,norm,mode,delta = visit(name,W,g[i],U[i],V[i],random[i])
                if mode!='none':
                    counts[i,('neg','flat','inject').index(mode)] += 1
                events.append((seed,t,name,'NA' if eig is None else '%.7g'%eig,
                               '%.7g'%norm,mode,'%.7g'%delta))
            g = W*(target-a[:,:,None]-b[:,None,:]-U@V.transpose(0,2,1))
        a += lr*(g.sum(2)-L*a)
        b += lr*(g.sum(1)-L*b)
        dU = g@V-L*U
        V += lr[:,:,None]*(g.transpose(0,2,1)@U-L*V)
        U += lr[:,:,None]*dU
    return rows,events


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--first',type=int,default=79101)
    cli.add_argument('--seeds',type=int,default=24)
    cli.add_argument('--out',type=Path,default=Path('repairs'))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for kind in ('signal','weak','null','dormant','perm'):
            with (args.out/(kind+'.tsv')).open('w') as f, (args.out/(kind+'_events.tsv')).open('w') as h:
                w,e = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (f,h))
                w.writerow(HEADER)
                e.writerow(EVENT)
                specs = [(s,kind) for s in range(args.first,args.first+args.seeds)]
                for rows,events in pool.map(run,specs):
                    w.writerows(rows)
                    e.writerows(events)
                    f.flush()
                    h.flush()
            print(kind,flush=True)
