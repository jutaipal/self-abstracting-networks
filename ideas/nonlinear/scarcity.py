"""Compare rank paths with equal caps on the number of compact refit iterations."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from benchmark import METRICS
from core import data, init, predict, score, train
from edit import knots, polish, sources
from grow import path


def independent(train_set,valid,z):
    t = knots(train_set,z[:,:10])
    for k in range(1,11):
        first = (z[:,:k],-t[:k],np.zeros(k),np.zeros(len(z)),np.zeros(1))
        net,nit = polish(train_set,first,steps=36)
        yield np.mean((predict(valid[0],net)-valid[1])**2),net,nit


def run_job(job):
    n,seed = job
    tr,va,te,truth = data(seed,n=n)
    va = tuple(v[:n//3] for v in va)
    x,y = tr
    _,wide,_ = train(tr,va,init(x.shape[1],96,seed+10000,y.mean()),seed)
    src = sources(tr,wide)
    paths = {
        'moment':independent(tr,va,src['moment']),
        'curvature':independent(tr,va,src['curvature']),
        'grow':path(tr,va),
        'grow_light':path(tr,va,pen=.1),
        'hybrid':path(tr,va,start=src['curvature'][:,:4]),
    }
    rows = []
    for label,models in paths.items():
        options = list(models)
        loss,net,_ = min(options,key=lambda x:x[0])
        metrics = score(net,te,truth)
        rows.append([n,seed,label,len(net[1]),sum(m[2] for m in options),
                     *(f'{a:.10g}' for a in (loss,*metrics))])
    return rows


if __name__ == '__main__':
    jobs = [(n,seed) for n in (768,1536) for seed in range(8801,8821)]
    with Path(__file__).with_name('scarcity.tsv').open('w') as f, ProcessPoolExecutor(4) as ex:
        out = csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow(['case','seed','method','width','iterations','validation',*METRICS])
        for i,rows in enumerate(ex.map(run_job,jobs),1):
            out.writerows(rows)
            if i%4==0:
                print(i,len(jobs),flush=True)
