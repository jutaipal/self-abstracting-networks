"""Rollback after a matched trial continuation. Run in midstream_crystallisation."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from plumber import N, L, LR, VISITS, visit, world
from component import proposal, SCALE, PULL, FORK, LENGTH

TRIAL = 24
EDITS = tuple(t for t in VISITS if t >= FORK+LENGTH)
READS = (316,562,1000)
METHODS = ('alternate','plumber')
MODES = ('always','plain','weighted')
ARMS = [('none','none')]+[(m,g) for m in METHODS for g in MODES]
K = len(ARMS)
MONITOR = np.array([i for i,(_,g) in enumerate(ARMS) if g!='always' and i])
KINDS = ('weak','signal','null','wrong','perm')
OUT = Path('memory')
SCORE = 'seed step method policy all rare other signed fp cat excess kept'.split()
LOG = 'seed step method policy mode gain change weighted_change restore test_change rare_change'.split()


def output(state):
    a,b,u,v = state
    return a[:,:,None]+b[:,None,:]+u@v.transpose(0,2,1)


def copy_rows(state,index):
    # Full-batch plain GD has no optimiser state besides the current parameters.
    return tuple(x[index].copy() for x in state)


def decide(y, old, edited, weights):
    change = (edited-y)**2-(old-y)**2
    return change.mean(1), (change@weights)/weights.sum()


def initial_factors(seed,rng,width=3,n=N):
    """Keep the original three columns identical when adding capacity."""
    if width < 3 or width > n:
        raise ValueError('width must be between 3 and the table size')
    factors = [rng.normal(0,.12,(1,n,3)) for _ in range(2)]
    if width == 3:
        return factors
    extra = np.random.default_rng([seed,437])
    return [np.concatenate((v,extra.normal(0,.12,(1,n,width-3))),axis=2)
            for v in factors]


def fit(seed, train, target, check, confirmation, bank, rng, width=3, diagnostics=None):
    """Only visible labels enter. Diagnostic snapshots never feed back."""
    n = len(train)
    assert train.shape==(n,n)
    assert not (train & check).any() and np.all(target[~train]==0)
    assert np.all(confirmation[~check]==0)
    groups = np.array_split(np.random.default_rng([seed,215]).permutation(
        np.flatnonzero(check)),len(EDITS))
    assert all(len(x)>0 for x in groups)
    assert len(np.unique(np.concatenate(groups)))==check.sum()
    assert all(t+TRIAL<next_t for t,next_t in zip(EDITS,EDITS[1:]))
    W = train*(n/train.sum())
    a,b = np.zeros((2,K,n))
    U,V = [np.repeat(x,K,axis=0) for x in initial_factors(seed,rng,width,n)]
    U[:,:,2] = V[:,:,2] = 0.
    state = (a,b,U,V)
    keep = np.zeros(K,int)
    pending = None
    snapshots, audits = {}, []
    for t in range(max(READS)+1):
        pred = output(state)
        if pending is not None and t==pending+TRIAL:
            old = pred[K:]
            edited = pred[MONITOR]
            j = groups[EDITS.index(pending)]
            plain,weighted = decide(confirmation.flat[j],old.reshape(len(old),-1)[:,j],
                                    edited.reshape(len(old),-1)[:,j],importance.flat[j])
            for bidx,i in enumerate(MONITOR):
                method,policy = ARMS[i]
                mode,gain = moves[i]
                if mode=='none':
                    assert np.array_equal(old[bidx],edited[bidx])
                    continue
                reject = (weighted if policy=='weighted' else plain)[bidx] >= 0.
                if reject:
                    for x in state:
                        x[i] = x[K+bidx]
                    keep[i] -= 1
                audits.append(((seed,pending,method,policy,mode,gain,plain[bidx],
                                weighted[bidx],int(reject)),old[bidx].copy(),edited[bidx].copy()))
            state = copy_rows(state,slice(0,K))
            pred = output(state)
            pending = None
        if t in READS:
            assert pending is None and np.isfinite(pred).all()
            snapshots[t] = (pred.copy(),keep.copy())
        if t==max(READS):
            break
        if t==FORK:
            assert np.all(pred==pred[0])
            p,q = proposal((target-pred[0])*train,train,bank)
            if diagnostics is not None:
                diagnostics['chosen'] = int(np.argmax(abs(bank[0]@p)))
                diagnostics['fork_rmse'] = np.sqrt(np.mean((target[train]-pred[0][train])**2))
            importance = 1.+n*n*np.outer(p,q)**2
            scale = SCALE*np.sqrt(n/N)
            p,q = scale*p,scale*q
            state[2][:,:,2] = p
            assert np.all(state[3][:,:,2]==0)
        if t in EDITS:
            assert pending is None
            # Freeze the old state before visit mutates either factor. Continue its
            # unmodified copy in the same batch so the two sides have equal age.
            saved = copy_rows(state,MONITOR)
            state = tuple(np.concatenate((x,y)) for x,y in zip(state,saved))
            pending,moves = t,{}
            for i,(method,policy) in enumerate(ARMS[1:],1):
                _,_,mode,gain = visit(method,W,W*(target-pred[i]),state[2][i],state[3][i],rng)
                moves[i] = mode,gain
                keep[i] += int(mode!='none')
            pred = output(state)
        a,b,U,V = state
        g = W*(target-pred)
        du,dv = g@V-L*U,g.transpose(0,2,1)@U-L*V
        if FORK<=t<FORK+LENGTH:
            du[:,:,2] += PULL*(p-U[:,:,2])
            dv[:,:,2] += PULL*(q-V[:,:,2])
        a += LR*(g.sum(2)-L*a)
        b += LR*(g.sum(1)-L*b)
        U += LR*du
        V += LR*dv
    return snapshots,audits


def fmt(row):
    return [format(v,'.9g') if isinstance(v,(float,np.floating)) else str(v) for v in row]


def run(spec, poison=False, width=3, diagnostics=None, dataset=None):
    seed,kind = spec
    y,train,check,test,truth,block,bank,wrong,related,rng,_ = (world(seed,512,'weak' if kind=='wrong' else kind)
        if dataset is None else dataset(seed,kind))
    if poison:
        y[test] = np.nan
    target,confirm = np.where(train,y,0.),np.where(check,y,0.)
    snapshots,audits = fit(seed,train,target,check,confirm,wrong if kind=='wrong' else bank,rng,width,diagnostics)
    if diagnostics is not None:
        diagnostics['hit'] = int(diagnostics['chosen']==related) if kind!='wrong' else -1
    # Offline evaluation begins after all edit choices. Endpoint-only selection is
    # a separate comparison using the full confirmation set without sequential edits.
    rare,other = test & (block!=0),test & (block==0)
    assert rare.any()
    h = .25 if kind in ('weak','wrong','null') else .8
    rows,log = [],[]
    def rmse(err,mask):
        return np.sqrt(np.mean(err[mask]**2))
    for t,(pred,keep) in snapshots.items():
        models = [(m,g,pred[i],keep[i]) for i,(m,g) in enumerate(ARMS)]
        for i,(method,mode) in enumerate(ARMS):
            if mode=='always':
                use = np.sum((pred[i][check]-confirm[check])**2)<np.sum((pred[0][check]-confirm[check])**2)
                models.append((method,'whole',pred[i if use else 0],keep[i] if use else 0))
        for method,policy,z,n in models:
            if diagnostics is not None:
                diagnostics[t,method,policy] = np.sqrt(np.mean((z[train]-target[train])**2))
            err = z-truth
            signal = err if kind=='null' else err+block
            rows.append(fmt((seed,t,method,policy,rmse(err,test),rmse(err,rare),rmse(err,other),
                             (signal[rare]*np.sign(block[rare])>=h).mean(),
                             (abs(err[other])>=h).mean(),(abs(err[test])>1.6).mean(),
                             np.maximum(abs(err[test])-1.6,0.).mean(),n)))
    for entry,old,new in audits:
        log.append(fmt((*entry,*(rmse(new-truth,m)-rmse(old-truth,m) for m in (test,rare)))))
    return rows,log


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=OUT)
    cli.add_argument('--first',type=int,default=82101)
    cli.add_argument('--seeds',type=int,default=32)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for name in KINDS:
            with (args.out/(name+'.tsv')).open('w') as f,(args.out/(name+'_events.tsv')).open('w') as h:
                w,e = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (f,h))
                w.writerow(SCORE)
                e.writerow(LOG)
                for rows,log in pool.map(run,[(s,name) for s in range(args.first,args.first+args.seeds)]):
                    w.writerows(rows)
                    e.writerows(log)
                    f.flush()
                    h.flush()
            print(name,flush=True)
