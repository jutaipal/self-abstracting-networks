"""Scale the observation graph along with the rank. Independent follow-up."""
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np
from width_pilot import pair, HEADER, EVENT, OUT
from run import BANK

N, K = 64,14
FIRST,COUNT = 84101,16
KINDS = ('weak','signal','null','wrong','perm')


def large_world(seed,kind):
    rng,src,split,shuffle,init = map(np.random.default_rng,np.random.SeedSequence(seed).spawn(5))
    def dense():
        x = rng.normal(size=(N,6))
        return np.linalg.qr(x-x.mean(0))[0]*np.sqrt(N)
    def sparse(gen):
        x = np.zeros(N)
        x[gen.choice(N,K,replace=False)] = gen.choice([-1.,1.],K)
        return x
    coef = np.tile([1.,.8],3)/np.sqrt(3)
    bulk = rng.normal(size=(N,1))+rng.normal(size=N)+(dense()*coef)@dense().T
    x,y = sparse(rng),sparse(rng)
    block = (.5 if kind in ('weak','wrong') else 1.6)*np.outer(x,y)
    truth = bulk+(0 if kind=='null' else block)
    labels = truth+rng.normal(0,.3,(N,N))
    order = split.permutation(N*N).reshape(N,N)
    train,check,test = order<2048,(order>=2048)&(order<2816),order>=2816
    assert np.all(train.astype(int)+check+test==1)
    if kind=='perm':
        for mask in (train,check):
            labels[mask] = shuffle.permutation(labels[mask])
    # Relocate two of fourteen positions per axis, retaining the original 6/7 overlap.
    def move(v):
        z = v.copy()
        ix = src.choice(np.flatnonzero(v),2,replace=False)
        dest = src.choice(np.flatnonzero(v==0),2,replace=False)
        z[dest],z[ix] = v[ix],0
        return z
    related = np.outer(move(x),move(y))
    assert ((related!=0)&(block!=0)).sum()==144
    tasks = [related]+[np.outer(sparse(src),sparse(src)) for _ in range(BANK-1)]
    order = src.permutation(BANK)
    left,_,right = np.linalg.svd(1.6*np.array(tasks)[order]+src.normal(0,.5,(BANK,N,N)))
    bank = left[:,:,0], right[:,0,:]
    wrong = tuple(b[:,src.permutation(N)] for b in bank)
    return labels,train,check,test,truth,block,bank,wrong,int(order.argmin()),init,related!=0


def run(spec,poison=False):
    return pair(spec,poison,(7,),large_world)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for kind in KINDS:
            with (OUT/('large_'+kind+'.tsv')).open('w') as f,(OUT/('large_'+kind+'_events.tsv')).open('w') as h:
                a,b = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (f,h))
                a.writerow(HEADER)
                b.writerow(EVENT)
                for rows,events in pool.map(run,[(s,kind) for s in range(FIRST,FIRST+COUNT)]):
                    a.writerows(rows)
                    b.writerows(events)
                    f.flush()
                    h.flush()
            print(kind,flush=True)
