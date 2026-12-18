#!/usr/bin/env python3
"""Synthetic adapter smoke, not an IBIS result."""
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from ibis_pwm import train
import tempfile

def generate(rng, n, motif=None):
    x=rng.choice(list('ACGT'), size=(n,40))
    if motif:
        m=np.array(list(motif))
        for row in x:
            start=rng.integers(0,41-len(m))
            seq=m.copy(); mutation=rng.random(len(seq))<0.08
            seq[mutation]=rng.choice(list('ACGT'),mutation.sum())
            row[start:start+len(m)]=seq
    return [''.join(row) for row in x]

def parse_pfm(path):
    blocks=Path(path).read_text().strip().split('\n\n')
    return [np.array([[float(x) for x in row.split()] for row in b.splitlines()[1:]]) for b in blocks]

def score(seqs, p):
    lookup={c:i for i,c in enumerate('ACGT')}
    x=np.array([[lookup[c] for c in s] for s in seqs])
    w=np.lib.stride_tricks.sliding_window_view(x,len(p),axis=1)
    log=np.log((p+1e-5)/0.25)
    f=log[np.arange(len(p)),w].sum(axis=-1).max(axis=-1)
    rc=log[::-1,::-1][np.arange(len(p)),w].sum(axis=-1).max(axis=-1)
    return np.maximum(f,rc)

if __name__=='__main__':
    rng=np.random.default_rng(1729); motif='CCGGAAGT'
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp); s=generate(rng,4000,motif); b=generate(rng,4000)
        for filename,seqs in [('signal.seq',s),('background.seq',b)]:
            (d/filename).write_text('\n'.join(seqs)+'\n')
        out=Path('smoke_submission.txt')
        meta=train('SYNTHETIC',d/'signal.seq',d/'background.seq',out,threads=4,top_n=20,fast=True)
        test=generate(rng,2000,motif)+generate(rng,2000); y=np.repeat([1,0],2000)
        for i,p in enumerate(parse_pfm(out),1):
            scores=score(test,p); print(i,''.join('ACGT'[j] for j in p.argmax(axis=1)),roc_auc_score(y,scores),average_precision_score(y,scores))
        print(meta)
