"""Reuse fixed teacher checkpoints. New C panel rotates image roles and seeds."""
from pathlib import Path
import gzip
import json
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits
from benchmarks.neural_graph.train import fit
from san.hasa.neural_archive import read_archive
from san.hasa.switch_reader import decode

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
GROUPS = ('trained','exchanged','permuted','fresh')
KEYS = dict(trained=range(81101,81109),permuted=range(81201,81205),
            exchanged=range(77201,77209),fresh=range(89101,89109))


def fetch(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def save(path,obj):
    blob = json.dumps(obj,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
    path.write_bytes(gzip.compress(blob,compresslevel=6,mtime=0) if path.suffix=='.gz' else blob)


def data(group):
    x,y = load_digits(return_X_y=True)
    x = x.astype(np.int64)
    if group=='fresh':
        ids = {}
        previous = np.array([],int)
        blocks = np.split(np.arange(len(y)),[357,939,1072,1657])
        tags = ['test','donor_train','donor_validation','target_train','target_validation']
        for key,idx in zip(tags,blocks,strict=True):
            if len(previous):
                idx = idx[cdist(x[idx],x[previous]).min(1)>10]
            ids[key] = idx.tolist()
            previous = np.r_[previous,idx]
    else:
        partitions = fetch(BENCH/'recipient_transfer/results/splits.json.gz')
        ids = partitions['exchanged' if group=='exchanged' else 'ordinary']['indices']
    d = {k:(x[ix],y[ix]) for k,ix in ids.items()}
    distances = {}
    for j,k in enumerate(d):
        for l in list(d)[:j]:
            assert not (set(ids[k]) & set(ids[l]))
            distance = float(cdist(d[k][0],d[l][0]).min())
            assert distance>10
            distances[k+'_'+l] = distance
    return d,dict(ids=ids,distances=distances,seeds=list(KEYS[group]))


def original(group, d,info):
    if group=='fresh':
        fits = [fit(d['target_train'],d['target_validation'],seed) for seed in KEYS[group]]
        info['training'] = [trace for _,trace in fits]
        return [net for net,_ in fits]
    if group=='exchanged':
        return decode((BENCH/'nonlinear_transfer/results/exchanged.bin').read_bytes())
    return [read_archive((BENCH/f'continuous_transfer/results/{k}.snr').read_bytes())
            for k in KEYS[group]]


def partcode(group):
    return bytes.fromhex(fetch(BENCH/'part_residuals/results/rules.json.gz')[group]['centre']['writer'])


def variants(x, d):
    shifted = np.zeros_like(x.reshape(-1,8,8))
    shifted[:,:,1:] = x.reshape(-1,8,8)[:,:,:-1]
    moved = shifted.reshape(-1,64)
    ref = np.vstack([v[0] for k,v in d.items() if k!='test'])
    keep = cdist(moved,ref).min(1)>10
    return moved[keep],keep
