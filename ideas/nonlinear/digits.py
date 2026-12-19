"""Off-model test. Predict parity from 8 by 8 handwritten digits."""
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from benchmark import fit
from core import predict


def splits(seed, whiten):
    x,label = load_digits(return_X_y=True)
    a,b = train_test_split(np.arange(len(label)),train_size=1200,stratify=label,
                           random_state=seed)
    tr,va = train_test_split(a,train_size=900,stratify=label[a],random_state=seed+1)
    x -= x[tr].mean(0)
    _,s,v = np.linalg.svd(x[tr],full_matrices=False)
    x = x @ v[:32].T
    scale = s[:32]/np.sqrt(len(tr))
    x /= scale if whiten else np.sqrt(np.mean(scale**2))
    y = (2*(label%2)-1).astype(float)
    return [(x[idx],y[idx]) for idx in (tr,va,b)]


def evaluate(job):
    seed,whiten = job
    tr,va,te = splits(seed,whiten)
    models = fit(tr,va,seed)
    result = []
    for method, (loss,net,_) in models.items():
        out = predict(te[0],net)
        mse = np.mean((out-te[1])**2)
        accuracy = np.mean((out>=0)==(te[1]>0))
        result.append(['whitened' if whiten else 'scaled',seed,method,len(net[1]),
                       f'{loss:.10g}',f'{mse:.10g}',f'{accuracy:.10g}'])
    return result


if __name__ == '__main__':
    jobs = [(seed,whiten) for whiten in (False,True) for seed in range(8701,8713)]
    with Path(__file__).with_name('digits.tsv').open('w') as f, ProcessPoolExecutor(4) as ex:
        out = csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow(['case','seed','method','width','validation','risk','accuracy'])
        for i,rows in enumerate(ex.map(evaluate,jobs),1):
            out.writerows(rows)
            if i%4==0:
                print(i,len(jobs),flush=True)
