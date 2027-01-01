"""Post-fit waveform similarity audit. Keep all original test items and scores."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.signal import correlate, butter, sosfilt
from .data import read


def audit(root,results,task):
    with (results/(task+'.tsv')).open() as f:
        rows = list(csv.DictReader(f,delimiter='\t'))
    def norm(x):
        x=x-x.mean()
        return x/np.linalg.norm(x)
    def score(x,y):
        return float(np.max(abs(correlate(x,y,method='fft'))))
    xs = [norm(read(root/r['path'])) for r in rows]
    train = [i for i,r in enumerate(rows) if r['split']!='test']
    pairs = []
    for i,r in enumerate(rows):
        if r['split']!='test':
            continue
        value,j = max((score(xs[i],xs[j]),j) for j in train)
        filt = butter(5,900,btype='highpass',fs=16000,output='sos')
        high = [norm(sosfilt(filt,xs[k])) for k in (i,j)]
        peaks = [float(np.argmax(abs(np.fft.rfft(xs[k],16000)))) for k in (i,j)]
        pairs.append(dict(item=r['path'],neighbor=rows[j]['path'],xcorr=value,
                          highpass_xcorr=score(*high),strongest_Hz=peaks,
                          correct=r['hierarchy']==r['label']))
    return sorted(pairs,key=lambda r:-r['xcorr'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    stats = {k:audit(args.data,args.out,k) for k in ('onset','vowel')}
    (args.out/'neighbors.json').write_text(json.dumps(stats,indent=2)+'\n')
    for k,s in stats.items():
        retained=[z for z in s if z['xcorr']<.95]
        print(k,s[:2],sum(z['correct'] for z in retained),len(retained))
