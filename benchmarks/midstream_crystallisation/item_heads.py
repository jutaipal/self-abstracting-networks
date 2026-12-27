"""Fresh seed replication and controls for ITEMS.md. See ITEM_HEADS.md."""
import csv
import ctypes as ct
import resource
import time

import numpy as np
import hierarchy as h
import item_ladder as ladder

FIRST = 91501
N = 12
BUDGET = ((8,16),(16,8),(32,4),(8,32),(16,16),(32,8))
GRID = BUDGET + ((16,10),(16,12),(16,14))
ARMS = ('linear','shared','local','frozen')
FIELDS = ('seed control items degree step arm known_mse new_mse familiar new '
          'all_new sign_error catastrophic excess').split()
local = ct.CDLL(str(ladder.OUT.resolve().parent/'item_heads.so')).local_steps
local.argtypes = [ladder.ds,ct.c_int,ladder.ds,ct.c_int,ladder.ints,ladder.ints,
                  ladder.ds,ct.c_int]+[ct.c_double]*3
local.restype = None


def halves(i,j,ix,rng):
    # Alternate edges along closed even trails in a bipartite graph.
    n = i.max()+1
    adj = [[] for _ in range(n*2)]
    for e in rng.permutation(ix):
        adj[i[e]].append(e)
        adj[n+j[e]].append(e)
    seen = set()
    parts = [[],[]]
    for start in range(2*n):
        v = start
        turn = 0
        while adj[v]:
            e = adj[v].pop()
            if e in seen:
                continue
            seen.add(e)
            parts[turn].append(e)
            turn ^= 1
            v = i[e]+n+j[e]-v
        assert v==start and turn==0
    assert len(seen)==len(ix)
    return [np.asarray(part) for part in parts]


def extend(seed,control):
    data,checks,test = ladder.design(seed,control)
    rng = np.random.default_rng([seed,915])
    for b,d in ((16,16),(32,8)):
        x,i,j,y,w,q = data[b,d]
        cut = 8*b*8 if b==16 else 0
        a,c = halves(i,j,np.arange(cut,len(i)),rng)
        if b==16:
            first,_ = halves(i,j,a,rng)
            last,_ = halves(i,j,c,rng)
            additions = [(10,first),(12,a),(14,np.r_[a,last])]
        else:
            additions = [(4,a)]
        for degree,extra in additions:
            ix = np.r_[np.arange(cut),extra]
            data[b,degree] = (x,i[ix],j[ix],y[ix],w,q)
    for b,d in GRID:
        _,i,j,y,_,_ = data[b,d]
        assert len(y)==8*b*d and np.isfinite(y).all()
        for ids in (i,j):
            assert np.all(np.bincount(ids,minlength=8*b)==d)
        if b==16 and d>8:
            small = data[b,d-2]
            assert set(zip(*small[1:4])) <= set(zip(i,j,y))
    return data,checks,test


def separate(args,rate,steps):
    x,i,j,y,w,q = args
    state = np.r_[w.ravel(),np.tile(q.ravel(),16)]
    inputs = (state,x.shape[2],np.ascontiguousarray(x),len(y),
              i.astype(np.int32),j.astype(np.int32),np.ascontiguousarray(y))
    last = 0
    output = {}
    for t in steps:
        local(*inputs,t-last,h.RATE,rate,h.RIDGE)
        assert np.isfinite(state).all()
        output[t] = (state[:384].reshape(w.shape).copy(),state[384:].reshape(2,8,6,2).copy())
        last = t
    return output


def fit(args,ablate):
    base = ladder.fit(*args)
    extra = [separate(args,r,ladder.STEPS) for r in (h.HEAD_RATE,0.)] if ablate else []
    def predict(t,x):
        values = list(ladder.predict(x,base[t]))
        for model in extra:
            w,q = model[t]
            u,v = (np.tanh(x@w)@q).reshape(2,-1,2)
            values.append(u@v.T)
        return np.stack(values)
    return predict


def validate(predict,checks):
    x,v,mask,y,z = checks
    return {t:np.array([np.mean((predict(t,xx)[:,mask]-yy)**2,axis=1)
                        for xx,yy in ((x,y),(v,z))]) for t in ladder.STEPS}


def report(predict,test):
    x,m,y,v,z = test
    for t in ladder.STEPS:
        a = predict(t,x)[:,m]-y[m]
        fresh = predict(t,v)
        error = fresh-z
        rms = lambda e: np.sqrt(np.mean(e**2,axis=1))
        yield t,np.stack([rms(a),rms(error[:,~h.LOCAL]),rms(error.reshape(len(a),-1)),
                          (fresh[:,~h.LOCAL]*z[~h.LOCAL]<0).mean(1),
                          (abs(error)>1.6).mean((1,2)),np.maximum(abs(error)-1.6,0).mean((1,2))])


def run(seed,control):
    data,checks,test = extend(seed,control)
    rows = []
    for b,d in (BUDGET[3:] if control else GRID):
        predict = fit(data[b,d],(b,d) in BUDGET[3:])
        val = validate(predict,checks)
        for t,metrics in report(predict,test):
            for arm,values in zip(ARMS,np.vstack([val[t],metrics]).T):
                rows.append([seed,int(control),b,d,t,arm,*[f'{v:.10g}' for v in values]])
    return rows


def verify():
    seed = 91599
    clean,checks,test = extend(seed,False)
    ctrl,cc,tt = extend(seed,True)
    for a,b in zip(test,tt):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(checks,cc):
        np.testing.assert_array_equal(abs(a),abs(b))
    for key in GRID:
        for a,b in zip(clean[key],ctrl[key]):
            np.testing.assert_array_equal(abs(a),abs(b))
    for key in BUDGET[3:]:
        args = clean[key]
        x,i,j,y,w,q = args
        # Two explicit dense steps check the untied head after symmetry breaks.
        for rate in (0.,h.HEAD_RATE):
            rw = w.copy()
            rq = np.tile(q,(2,8,1,1))
            for t,(cw,cq) in separate(args,rate,(1,2)).items():
                act = np.tanh(x@rw)
                u,v = (act@rq).reshape(2,-1,2)
                g = np.zeros((len(u),len(v)))
                g[i,j] = (y-(u@v.T)[i,j])*64/len(y)
                dz = np.stack([g@v,g.T@u]).reshape(2,8,-1,2)
                dw = x.swapaxes(-1,-2)@((dz@rq.swapaxes(-1,-2))*(1-act**2))
                dq = act.swapaxes(-1,-2)@dz
                rw += h.RATE*(dw-h.RIDGE*rw)
                rq += rate*(dq-h.RIDGE*rq)
                for a,b in ((rw,cw),(rq,cq)):
                    np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-12)
    print('Smoke 91599 passed, including dense local and frozen two-step checks',flush=True)


if __name__=='__main__':
    start = time.process_time()
    verify()
    with (ladder.OUT/'heads.tsv').open('w') as f:
        writer = csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(FIELDS)
        for flag,n in ((False,N),(True,6)):
            for seed in range(FIRST,FIRST+n):
                rows = run(seed,flag)
                assert len(rows)==(60 if flag else 120)
                writer.writerows(rows)
                f.flush()
                print(seed,flag,len(rows),flush=True)
                if seed==FIRST:
                    assert rows==run(seed,flag)
                    print('Exact replay passed',flush=True)
    print('CPU seconds',time.process_time()-start,'peak RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
