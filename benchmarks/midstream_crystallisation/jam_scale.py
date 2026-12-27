"""Transfer frozen four-context scores to eight contexts. CPU only."""
import csv
from pathlib import Path
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from logjam import ag, name, p, predict, rates, train, loss, score, FORK, END
from jam_confirm import peak_scores

K,B = 8,8
N = K*B
GROUP = np.arange(N)//B
CROSS = GROUP[:,None]!=GROUP
VISITS = (FORK,740,900)
READS = (662,1000,END)
STUDIES = {'two':(88101,48,2),'four':(88201,32,4),'scramble':(88101,24,2)}
OUT = Path('scale8')
ARMS = ['gd','wave','scalar','local','refit','extra','random_extra',
        'adaptive','fixed_order','random_three','guard','adaptive_wave']+['site'+str(j) for j in range(K)]
SCHEDULE = .5*np.stack([rates(END-FORK,'wave' if a.endswith('wave') else
                            'scalar' if a=='scalar' else 'gd') for a in ARMS],axis=2)[:,:,:,None,None]
PEAKS,WEIGHTS = peak_scores()
HEADER = 'seed step arm cross within overall wrong catastrophic excess'.split()
SITES = 'seed site residual degree motif peak validation_gain'.split()
EVENTS = 'seed step arm site restored'.split()


def world(seed,kind,poison=False):
    rank = STUDIES[kind][2]
    rng,noise,split,init,flip = map(np.random.default_rng,np.random.SeedSequence([seed,880]).spawn(5))
    def factors():
        return np.vstack([np.linalg.qr(rng.normal(size=(B,rank)))[0] for _ in range(K)])*np.sqrt(B)
    amp = np.tile([1.,.75],rank//2)/np.sqrt(rank//2)
    truth = (factors()*amp)@factors().T
    y = truth+noise.normal(0,.35,truth.shape)
    order = np.empty((N,N),int)
    for i in range(0,N,B):
        for j in range(0,N,B):
            order[i:i+B,j:j+B] = (split.permutation(B)[:,None]+split.permutation(B))%B
    n = np.where(CROSS,1,6)
    fit,check,test = order<n,order==n,order>n
    assert np.all(fit.astype(int)+check+test==1)
    assert [m.sum() for m in (fit,check,test)]==[832,512,2752]
    if kind=='scramble':
        sign = flip.choice([-1.,1.],(K,K))
        np.fill_diagonal(sign,1.)
        y[~test] *= sign[GROUP[:,None],GROUP][~test]
    if poison:
        y[test] = np.nan
    w = fit*np.where(CROSS,1.,4.)/31
    np.testing.assert_allclose(w.sum(1),1)
    start = init.normal(0,.12,(2,N,rank))
    return (w,np.where(fit,y,0.),start),(check,np.where(check,y,0.)),(test,truth)


def edge_mse(state,w,y):
    e = (predict(state)-y)**2*(w>0)
    block = e.reshape(K,B,K,B).sum((1,3))/B
    np.fill_diagonal(block,0.)
    return block


def graph(block):
    high = (block>.8**2).astype(int)
    # Only 64 possible binary ordered edge patterns. Cache canonicalisation.
    table = {}
    motifs = np.zeros((K,2))
    for j in range(K):
        for a,b in combinations([i for i in range(K) if i!=j],2):
            ix = [a,b,j]
            A = high[np.ix_(ix,ix)]+1
            np.fill_diagonal(A,0)
            key = A.tobytes()
            if key not in table:
                k = ag.canonical([0,0,1],A)
                table[key] = np.array([WEIGHTS.get(k,0.),PEAKS.get(k,0.)])
            motifs[j] += table[key]
    return block.sum(0)+block.sum(1),high.sum(0)+high.sum(1),*motifs.T


def move(state,w,y,j):
    u,v = state
    a = GROUP==j
    m = w*y
    h = u[a].T@m[a][:,~a]@v[~a]+v[a].T@m[~a][:,a].T@u[~a]
    left,_,right = np.linalg.svd(h)
    z = state.copy()
    z[:,a] = state[:,a]@(left@right)
    np.testing.assert_allclose(predict(z)[~CROSS],predict(state)[~CROSS],atol=1e-12)
    return z


def fit(seed,data,validation):
    w,y,start = data
    check,confirm = validation
    assert np.all(y[w==0]==0) and not np.any((w>0)&check)
    assert np.all(confirm[~check]==0)
    rng = np.random.default_rng([seed,88300])
    folds = np.array_split(rng.permutation(np.flatnonzero(check)),len(VISITS))
    state = train(start,w,y,.5*rates(FORK,'gd'))
    features = graph(edge_mse(state,w,y))
    residual,degree,motif,peak = features
    order = np.argsort(-residual)
    random = rng.permutation(K)
    tie = rng.permutation(K)
    def best(x):
        return int(tie[np.argmax(x[tie])])
    choices = dict(residual=best(residual),degree=best(degree),
                   motif=best(motif) if motif.max()>0 else -1,peak=best(peak) if peak.max()>0 else -1)
    stack = []
    for arm in ARMS:
        z = np.pad(state,((0,0),(0,0),(0,1)))
        if arm=='random_extra':
            z[:,:,-1] = rng.normal(0,.12,(2,N))
        elif arm in ('local','refit','extra'):
            dest = z if arm=='extra' else z[:,:,:-1]
            p.visit('alternate' if arm=='refit' else 'plumber',w,w*(y-predict(state)),
                    dest[0],dest[1],rng)
        elif arm.startswith('site'):
            z[:,:,:-1] = move(state,w,y,int(arm[4:]))
        stack.append(z)
    z = np.stack(stack,axis=1)
    history,events = {},[]
    guard = ARMS.index('guard')
    last = FORK
    for t in sorted(set(VISITS)|set(READS)|{v+100 for v in VISITS}):
        if t>last:
            sched = SCHEDULE[:,last-FORK:t-FORK]
            if z.shape[1]>len(ARMS):
                sched = np.concatenate((sched,sched[:,:,guard:guard+1]),axis=2)
            z = train(z,w,y,sched)
        last = t
        if t==FORK+100:
            for i in (ARMS.index('extra'),ARMS.index('random_extra')):
                u,s,v = np.linalg.svd(predict(z[:,i]),full_matrices=False)
                r = state.shape[-1]
                z[0,i,:,:r] = u[:,:r]*np.sqrt(s[:r])
                z[1,i,:,:r] = v[:r].T*np.sqrt(s[:r])
            z = z[:,:,:,:-1].copy()
        if t-100 in VISITS:
            ii = folds[VISITS.index(t-100)]
            trial = predict(z[:,[guard,-1]]).reshape(2,-1)
            a,b = ((trial[:,ii]-confirm.flat[ii])**2).mean(1)
            if a>=b:
                z[:,guard] = z[:,-1]
            events[-1][-1] = int(a>=b)
            z = z[:,:-1].copy()
        if t in READS:
            assert z.shape[1:]==(len(ARMS),N,state.shape[-1])
            pred = predict(z)
            if t==READS[0]:
                val = score(pred,validation)
                gains = val[0]-val[-K:]
                np.testing.assert_allclose(pred[ARMS.index('adaptive')],pred[-K+order[0]],atol=1e-10)
            for i,arm in enumerate(ARMS):
                history[t,arm] = pred[i].copy()
            for arm,i in choices.items():
                history[t,arm] = pred[-K+i if i>=0 else 0].copy()
        if t in VISITS:
            h = VISITS.index(t)
            z = np.concatenate((z,z[:,guard:guard+1]),axis=1)
            for arm in ('adaptive','fixed_order','random_three','adaptive_wave','guard'):
                i = ARMS.index(arm)
                if arm=='fixed_order':
                    j = order[h]
                elif arm=='random_three':
                    j = random[h]
                else:
                    E = edge_mse(z[:,i],w,y)
                    j = np.argmax(E.sum(0)+E.sum(1))
                z[:,i] = move(z[:,i],w,y,j)
                events.append([seed,t,arm,j,-1])
    return history,[[seed,j,*[x[j] for x in features],gains[j]] for j in range(K)],events


def run(spec,poison=False):
    seed,kind = spec
    data,val,(test,truth) = world(seed,kind,poison)
    history,sites,events = fit(seed,data,val)
    rows = []
    for (t,a),pred in history.items():
        e = pred-truth
        vals = [*[np.sqrt((e[m]**2).mean()) for m in (test&CROSS,test&~CROSS,test)],
                (pred[test&CROSS]*truth[test&CROSS]<=0).mean(),(abs(e[test])>1.6).mean(),
                np.maximum(abs(e[test])-1.6,0).mean()]
        rows.append([seed,t,a,*[f'{x:.9g}' for x in vals]])
    return rows,sites,events


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for k,(first,n,_) in STUDIES.items():
            with (OUT/(k+'.tsv')).open('w') as h,(OUT/(k+'_sites.tsv')).open('w') as g,(OUT/(k+'_events.tsv')).open('w') as f:
                writers = [csv.writer(x,delimiter='\t',lineterminator='\n') for x in (h,g,f)]
                for writer,cols in zip(writers,[HEADER,SITES,EVENTS]):
                    writer.writerow(cols)
                for i,result in enumerate(pool.map(run,[(s,k) for s in range(first,first+n)])):
                    if i==0:
                        assert result==run((first,k),True)
                    for writer,rows in zip(writers,result):
                        writer.writerows(rows)
                    if (i+1)%8==0:
                        print(k,i+1,'/',n,flush=True)
