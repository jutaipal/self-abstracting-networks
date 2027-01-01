"""Exploratory replay, split IDs fixed in the previous pilot. No fitting."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from scipy.signal import correlate, find_peaks
from .check_vela import variants, store_rows
from .feedback import write,engine,utter,HERE,CORE,DB
from .data import read
from .model import frames


def fundamental(x):
    # Wide F0 range because of the high sustained test vowels. Select the
    # earliest substantial autocorrelation peak near the best one.
    y = x-x.mean()
    c = correlate(y,y,method='fft')[len(y)-1:]
    c = c/c[0]
    peaks = find_peaks(c)[0]
    peaks = peaks[(peaks>=16)&(peaks<=200)]
    if len(peaks)==0:
        raise ValueError('no F0')
    k = peaks[c[peaks]>=.95*c[peaks].max()][0]
    offset = .5*(c[k-1]-c[k+1])/(c[k-1]-2*c[k]+c[k+1])
    return float(16000/(k+offset)),float(c[k])


def profile(x):
    s = frames(x,False).mean(0)[CORE]
    return s-s.mean()


def run(root,out):
    with (HERE/'results/vowel.tsv').open() as f:
        rows = [r for r in csv.DictReader(f,delimiter='\t') if r['split']=='test']
    methods=variants()
    models={k:engine(methods[k]) for k in ('v4','prior','spectral_only','vela')}
    summary=[]
    for row in rows:
        x=read(root/row['path'])
        if hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()!=row['pcm_sha256']:
            raise ValueError(row['path'])
        hz,r = fundamental(x)
        result = dict(speaker=row['speaker'],vowel=row['label'],pitch=hz,autocorr=r)
        for name,synth in models.items():
            y = utter(synth,row['label'],hz,seed=78251)
            j = (len(y)-len(x))//2
            error = profile(x)-profile(y[j:j+len(x)])
            result[name] = float(DB*np.sqrt((error**2).mean()))
        summary.append(result)
    store_rows(out/'singing.tsv',summary)
    report={name:{s:float(np.mean([row[name] for row in summary if s in ('all',row['speaker'])]))
                  for s in ['all']+sorted({r['speaker'] for r in summary})} for name in models}
    write(out/'singing.json',report)
    print(report)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    run(args.data,args.out)
