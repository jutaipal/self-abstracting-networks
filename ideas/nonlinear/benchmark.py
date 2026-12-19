"""Compare post-training edits on new nonlinear regression problems."""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core import canonical, data, extract, init, predict, readout, score, train
from edit import knots, polish, sources

HERE = Path(__file__).resolve().parent
WIDTHS = (4,5,6,7,8,10)
CASES = ('orthogonal','overlap','tied','small')
METRICS = ['risk','alignment','rare_alignment','common_ratio','rare_ratio','rare_recall',
           'null_rms',*(f'ratio_{j}' for j in range(1,7))]


def fit(train_set,valid,seed):
    x,y = train_set
    d = x.shape[1]
    loss,wide,epoch = train(train_set,valid,init(d,96,seed+10000,y.mean()),seed)
    best = {'wide':(loss,wide,epoch)}

    def offer(label,model,steps=0):
        loss = np.mean((predict(valid[0],model)-valid[1])**2)
        if label not in best or loss < best[label][0]:
            best[label] = loss,model,steps

    u,t,_ = canonical(wide)
    offer('wide_readout',readout(train_set,valid,u,t)[1])
    # A continuation control with the affine skip and the same solver.
    improved,nit = polish(train_set,wide)
    offer('wide_refit',improved,nit)
    banks = sources(train_set,wide)
    banks['random'] = np.linalg.qr(np.random.default_rng(seed+20000).normal(size=(d,d)))[0]
    for method,z in banks.items():
        t = knots(train_set,z[:,:max(WIDTHS)])
        for k in WIDTHS:
            _,first,_ = readout(train_set,valid,z[:,:k],t[:k])
            offer(method+'_initial',first)
            final,nit = polish(train_set,first)
            offer(method,final,nit)
    # Test the third-moment offset identity without a new knot search.
    for k in WIDTHS:
        z,b = extract(wide,k)
        _,direct,_ = readout(train_set,valid,z,b)
        offer('analytic_initial',direct)
        final,nit = polish(train_set,direct)
        offer('analytic',final,nit)
    return best


def one(job):
    case,seed = job
    train_set,valid,test,truth = (data(seed,'orthogonal',n=768) if case=='small'
                                  else data(seed,case))
    best = fit(train_set,valid,seed)
    result = []
    for method,(val,net,steps) in best.items():
        scores = score(net,test,truth)
        training = np.mean((predict(train_set[0],net)-train_set[1])**2)
        result.append([case,seed,method,len(net[1]),steps,
                       *(f'{v:.10g}' for v in (training,val,*scores))])
    return result


def run(path,seeds,cases=CASES,workers=1):
    jobs = [(case,seed) for case in cases for seed in seeds]
    with path.open('w') as f, ProcessPoolExecutor(workers) as executor:
        out = csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow(['case','seed','method','width','steps','train','validation',*METRICS])
        for i,rows in enumerate(executor.map(one,jobs),1):
            out.writerows(rows)
            if i%4==0 or i==len(jobs):
                f.flush()
                print(f'{i}/{len(jobs)} done',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1))
    args = parser.parse_args()
    run(HERE/'nonlinear.tsv',range(8601,8613),workers=args.workers)
